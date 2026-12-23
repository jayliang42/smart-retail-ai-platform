"""Copilot conversation storage, checked against every available repository.

The PostgreSQL cases are skipped unless TEST_DATABASE_URL is configured. They use random owners and
clocks set in the past, so they neither need a clean database nor expire anyone else's rows.
"""

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from threading import Barrier
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from smart_retail.api.app import create_app
from smart_retail.copilot.agent import AgentSession, AgentTurn
from smart_retail.copilot.chat import (
    ChatService,
    ChatStatus,
    ConversationNotFoundError,
    ConversationStore,
)
from smart_retail.copilot.generators import ExtractiveAnswerGenerator
from smart_retail.copilot.models import GeneratedCopilotAnswer
from smart_retail.copilot.tools import (
    ToolDefinition,
    ToolExecutionResult,
    ToolGateway,
    ToolInvocation,
)
from smart_retail.domain import ActorRole, Conversation, ConversationMessage, Sku, Store
from smart_retail.knowledge.embedding import HashingEmbeddingProvider
from smart_retail.knowledge.models import KnowledgeSearchResult
from smart_retail.repositories import InMemoryRetailRepository, RetailRepository
from smart_retail.repositories.postgres import PostgresRetailRepository, build_session_factory
from smart_retail.security import ApiKeyAuthenticator, Principal

DATABASE_URL = os.getenv("TEST_DATABASE_URL")
requires_postgres = pytest.mark.skipif(
    not DATABASE_URL,
    reason="TEST_DATABASE_URL is required for PostgreSQL integration tests",
)

Reply = Callable[[str, Sequence[ToolExecutionResult]], AgentTurn]


def postgres_repository() -> PostgresRetailRepository:
    assert DATABASE_URL is not None
    return PostgresRetailRepository(build_session_factory(DATABASE_URL))


@pytest.fixture(params=["memory", pytest.param("postgres", marks=requires_postgres)])
def repository(request: pytest.FixtureRequest) -> RetailRepository:
    return InMemoryRetailRepository() if request.param == "memory" else postgres_repository()


@pytest.fixture
def owner() -> str:
    return f"owner-{uuid4().hex}"


class _Clock:
    def __init__(self) -> None:
        self.now = datetime.now(UTC) - timedelta(days=1000)

    def __call__(self) -> datetime:
        return self.now


@dataclass
class _Session:
    question: str
    reply: Reply

    def next_turn(self, tool_results: Sequence[ToolExecutionResult]) -> AgentTurn:
        return self.reply(self.question, tool_results)


class _StubModel:
    name = "stub_chat_agent"

    def __init__(self, reply: Reply) -> None:
        self.reply = reply
        self.questions: list[str] = []
        self.histories: list[list[str]] = []

    def start(
        self,
        question: str,
        context: Sequence[KnowledgeSearchResult],
        tools: Sequence[ToolDefinition],
        *,
        requester: str,
        history: Sequence[ConversationMessage] = (),
    ) -> AgentSession:
        del context, tools, requester
        self.questions.append(question)
        self.histories.append([message.content for message in history])
        return _Session(question, self.reply)


def answer(text: str) -> AgentTurn:
    return AgentTurn(
        answer=GeneratedCopilotAnswer(answer=text, citations=[], insufficient_evidence=True)
    )


def price_change(store_id: str, sku: str, price: str) -> AgentTurn:
    arguments: dict[str, object] = {
        "store_id": store_id,
        "sku": sku,
        "new_price": price,
        "reason": "promotion",
        "currency": None,
    }
    return AgentTurn(tool_calls=(ToolInvocation(f"call-{price}", "set_price", arguments),))


def seed(repository: RetailRepository) -> tuple[str, str]:
    suffix = uuid4().hex[:12]
    repository.create_store(Store(f"store-{suffix}", "Conversation Store"))
    repository.create_sku(Sku(f"sku-{suffix}", "Conversation SKU"))
    return f"store-{suffix}", f"sku-{suffix}"


def chat_service(
    repository: RetailRepository, model: _StubModel, store: ConversationStore | None = None
) -> ChatService:
    return ChatService(
        repository,
        HashingEmbeddingProvider(),
        ExtractiveAnswerGenerator(),
        model,
        store or ConversationStore(repository),
    )


def contents(conversation: Conversation) -> list[str]:
    return [message.content for message in conversation.messages]


def test_history_is_trimmed_and_expires_after_the_last_activity(
    repository: RetailRepository, owner: str
) -> None:
    clock = _Clock()
    store = ConversationStore(
        repository, maximum_messages=4, time_to_live=timedelta(hours=1), clock=clock
    )
    opened = store.open(None, owner)
    for index in range(3):
        clock.now += timedelta(minutes=50)
        store.record(opened, f"q{index}", f"a{index}")

    clock.now += timedelta(minutes=50)
    assert contents(store.open(opened.conversation_id, owner)) == ["q1", "a1", "q2", "a2"]
    clock.now += timedelta(minutes=50)
    store.open(opened.conversation_id, owner)
    clock.now += timedelta(minutes=61)
    with pytest.raises(ConversationNotFoundError):
        store.open(opened.conversation_id, owner)


def test_unknown_expired_and_foreign_conversations_look_the_same(
    repository: RetailRepository, owner: str
) -> None:
    clock = _Clock()
    store = ConversationStore(repository, clock=clock)
    expired = store.open(None, owner)
    clock.now += timedelta(days=1)
    foreign = store.open(None, f"other-{owner}")

    messages: set[str] = set()
    for conversation_id in (
        expired.conversation_id,
        foreign.conversation_id,
        "conv-unknown",
        "conv-\x00",
    ):
        with pytest.raises(ConversationNotFoundError) as error:
            store.open(conversation_id, owner)
        messages.add(str(error.value))
    assert len(messages) == 1


@pytest.mark.parametrize("trigger", ["create", "continue", "not found"])
def test_any_later_request_deletes_expired_conversations(
    repository: RetailRepository, owner: str, trigger: str
) -> None:
    clock = _Clock()
    store = ConversationStore(repository, clock=clock)
    expired = store.open(None, owner)
    clock.now += timedelta(hours=11)
    active = store.open(None, f"other-{owner}")
    clock.now += timedelta(hours=2)

    if trigger == "not found":
        with pytest.raises(ConversationNotFoundError):
            store.open("conv-unknown", active.owner)
    else:
        store.open(None if trigger == "create" else active.conversation_id, active.owner)

    def stored(conversation: Conversation) -> bool:
        long_ago = clock.now - timedelta(days=30)
        return (
            repository.open_conversation(
                conversation.conversation_id,
                conversation.owner,
                active_since=long_ago,
                now=clock.now,
            )
            is not None
        )

    assert not stored(expired)
    assert stored(active)


def test_the_limit_drops_the_least_recently_active_of_the_same_owner_only(
    repository: RetailRepository, owner: str
) -> None:
    clock = _Clock()
    store = ConversationStore(repository, maximum_conversations_per_owner=2, clock=clock)
    other = store.open(None, f"other-{owner}")
    conversations: list[Conversation] = []
    for _ in range(2):
        clock.now += timedelta(seconds=1)
        conversations.append(store.open(None, owner))
    clock.now += timedelta(seconds=1)
    store.open(conversations[0].conversation_id, owner)
    clock.now += timedelta(seconds=1)
    newest = store.open(None, owner)

    with pytest.raises(ConversationNotFoundError):
        store.open(conversations[1].conversation_id, owner)
    for kept in (other, conversations[0], newest):
        store.open(kept.conversation_id, kept.owner)


def test_text_that_postgres_rejects_does_not_fail_the_turn(
    repository: RetailRepository, owner: str
) -> None:
    store = ConversationStore(repository)
    opened = store.open(None, owner)

    store.record(opened, "nul \x00", "surrogate \ud800 牛奶")

    question, reply = contents(store.open(opened.conversation_id, owner))
    assert question.startswith("nul ")
    assert reply.endswith("牛奶")


def test_parallel_turns_keep_every_message_and_approval(
    repository: RetailRepository, owner: str
) -> None:
    store_id, sku = seed(repository)
    both_running = Barrier(2)

    def reply(question: str, results: Sequence[ToolExecutionResult]) -> AgentTurn:
        if results:
            return answer(f"reply to {question}")
        both_running.wait(timeout=10)
        return price_change(store_id, sku, question)

    service = chat_service(repository, _StubModel(lambda question, results: answer("hello")))
    principal = Principal(owner, ActorRole.MANAGER)
    first = service.chat("hi", principal=principal)
    model = _StubModel(reply)
    # Separate services share nothing but the repository, like two API instances.
    services = [chat_service(repository, model), chat_service(repository, model)]
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(
                item.chat, price, principal=principal, conversation_id=first.conversation_id
            )
            for item, price in zip(services, ["2.99", "3.99"], strict=True)
        ]
        requested = {
            result.approval_id for future in futures for result in future.result(30).tool_results
        }

    stored = ConversationStore(repository).open(first.conversation_id, owner)
    history = contents(stored)
    assert history[:2] == ["hi", "hello"]
    assert history[2:] in (
        ["2.99", "reply to 2.99", "3.99", "reply to 3.99"],
        ["3.99", "reply to 3.99", "2.99", "reply to 2.99"],
    )
    assert len(requested) == 2
    assert set(stored.pending_approval_ids) == requested


def test_a_turn_that_dies_loses_no_approval(repository: RetailRepository, owner: str) -> None:
    store_id, sku = seed(repository)
    principal = Principal(owner, ActorRole.MANAGER)
    stage = "request"

    def reply(question: str, results: Sequence[ToolExecutionResult]) -> AgentTurn:
        del question
        if stage == "request" and not results:
            return price_change(store_id, sku, "2.99")
        if stage == "step limit":
            return AgentTurn(tool_calls=(ToolInvocation("lookup", "find_stores", {"query": "x"}),))
        if stage == "answer":
            return answer("hello")
        raise RuntimeError("the process died")

    model = _StubModel(reply)
    conversations = ConversationStore(repository)
    service = chat_service(repository, model, conversations)
    opened = conversations.open(None, owner)

    def chat():
        return service.chat("hi", principal=principal, conversation_id=opened.conversation_id)

    # Dies after requesting an approval, before answering.
    with pytest.raises(RuntimeError):
        chat()
    [approval_id] = conversations.open(opened.conversation_id, owner).pending_approval_ids
    ToolGateway(repository).decide_and_execute(
        approval_id, approved=False, actor_id="pricing-1", actor_role=ActorRole.PRICING_LEAD
    )

    # Dies again while reporting the decision, which is therefore reported once more.
    stage = "die"
    with pytest.raises(RuntimeError):
        chat()
    stage = "step limit"
    failed = chat()
    assert failed.status is ChatStatus.FAILED
    assert len(failed.approval_updates) == 1
    assert ["UPDATES" in question for question in model.questions] == [False, True, True]

    # A turn that finished, even as failed, has reported it.
    stage = "answer"
    assert chat().approval_updates == ()


def test_a_conversation_removed_during_a_turn_is_restored(
    repository: RetailRepository, owner: str
) -> None:
    clock = _Clock()
    conversations = ConversationStore(
        repository, maximum_conversations_per_owner=1, clock=clock
    )
    principal = Principal(owner, ActorRole.MANAGER)
    evict = False

    def reply(question: str, results: Sequence[ToolExecutionResult]) -> AgentTurn:
        del results
        if evict:
            clock.now += timedelta(seconds=1)
            conversations.open(None, owner)
        return answer(f"reply to {question}")

    service = chat_service(repository, _StubModel(reply), conversations)
    first = service.chat("one", principal=principal)
    evict = True
    service.chat("two", principal=principal, conversation_id=first.conversation_id)

    restored = conversations.open(first.conversation_id, owner)
    assert contents(restored) == ["one", "reply to one", "two", "reply to two"]


def test_conversations_under_parallel_load_do_not_deadlock(
    repository: RetailRepository, owner: str
) -> None:
    def work(worker: int) -> None:
        store = ConversationStore(repository, maximum_conversations_per_owner=3)
        for index in range(10):
            conversation = store.open(None, owner)
            recorded = store.record(conversation, f"{worker}-{index}", "ok")
            assert contents(recorded) == [f"{worker}-{index}", "ok"]

    with ThreadPoolExecutor(max_workers=8) as executor:
        for future in [executor.submit(work, worker) for worker in range(8)]:
            future.result(timeout=30)


@requires_postgres
def test_no_database_connection_is_held_during_a_model_call(owner: str) -> None:
    assert DATABASE_URL is not None
    sessions = build_session_factory(DATABASE_URL)
    checked_out: list[str] = []

    def reply(question: str, results: Sequence[ToolExecutionResult]) -> AgentTurn:
        del question, results
        checked_out.append(sessions.kw["bind"].pool.status())
        return answer("hello")

    chat_service(PostgresRetailRepository(sessions), _StubModel(reply)).chat(
        "hi", principal=Principal(owner, ActorRole.MANAGER)
    )

    assert len(checked_out) == 1
    assert "Current Checked out connections: 0" in checked_out[0]


@requires_postgres
def test_another_api_instance_continues_the_conversation(owner: str) -> None:
    store_id, sku = seed(postgres_repository())
    keys = {
        "manager": Principal(owner, ActorRole.MANAGER),
        "pricing": Principal("pricing-1", ActorRole.PRICING_LEAD),
    }

    def instance(model: _StubModel) -> TestClient:
        return TestClient(
            create_app(
                postgres_repository(),
                agent_model=model,
                authenticator=ApiKeyAuthenticator(keys),
            )
        )

    first_instance = instance(
        _StubModel(
            lambda _, results: (
                answer("Waiting for approval.") if results else price_change(store_id, sku, "3.49")
            )
        )
    )
    first = first_instance.post(
        "/copilot/chat", json={"message": "Set it to 3.49"}, headers={"X-API-Key": "manager"}
    ).json()
    [pending] = first["pending_approvals"]

    model = _StubModel(lambda _, results: answer("It is applied."))
    second_instance = instance(model)
    body = {"message": "Did it go through?", "conversation_id": first["conversation_id"]}
    decided = second_instance.post(
        f"/approvals/{pending['approval_id']}/decision",
        json={"approved": True},
        headers={"X-API-Key": "pricing"},
    )
    stolen = second_instance.post("/copilot/chat", json=body, headers={"X-API-Key": "pricing"})
    second = second_instance.post("/copilot/chat", json=body, headers={"X-API-Key": "manager"})

    assert decided.json()["status"] == "executed"
    assert stolen.status_code == 404
    assert second.status_code == 200
    assert model.histories == [["Set it to 3.49", "Waiting for approval."]]
    assert second.json()["pending_approvals"] == []
    [update] = second.json()["approval_updates"]
    assert update.startswith("Approved by pricing-1")
    assert update in model.questions[0]
