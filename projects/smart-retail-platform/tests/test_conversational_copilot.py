"""Tests for the conversational Copilot redesign: tools, patrol, chat, inbox and CLI."""

import io
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from smart_retail.api.app import create_app
from smart_retail.copilot.agent import AgentSession, AgentTurn
from smart_retail.copilot.chat import ChatService, ConversationNotFoundError, ConversationStore
from smart_retail.copilot.cli import format_findings, run_chat
from smart_retail.copilot.generators import ExtractiveAnswerGenerator
from smart_retail.copilot.models import ConversationMessage, GeneratedCopilotAnswer
from smart_retail.copilot.tools import (
    ToolDefinition,
    ToolExecutionResult,
    ToolGateway,
    ToolInvocation,
    ToolStatus,
)
from smart_retail.copilot.triage import Priority, assess_device, triage_stores
from smart_retail.domain import (
    ActorRole,
    Device,
    DeviceEvent,
    DeviceEventRecord,
    DeviceStatus,
    DeviceType,
    InventoryAdjustment,
    Sku,
    Store,
)
from smart_retail.knowledge.embedding import HashingEmbeddingProvider
from smart_retail.knowledge.ingestion import ingest_knowledge_manifest
from smart_retail.knowledge.models import KnowledgeSearchResult
from smart_retail.repositories.memory import InMemoryRetailRepository
from smart_retail.security import ApiKeyAuthenticator, Principal

KNOWLEDGE_MANIFEST = Path(__file__).parents[1] / "data" / "knowledge" / "manifest.json"
NOW = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
KEYS = {
    "manager-key": Principal("manager-1", ActorRole.MANAGER),
    "pricing-key": Principal("pricing-1", ActorRole.PRICING_LEAD),
    "operator-key": Principal("operator-1", ActorRole.OPERATOR),
}


def seeded_repository() -> InMemoryRetailRepository:
    repository = InMemoryRetailRepository()
    repository.create_store(Store("store-1", "Chicago Loop"))
    repository.create_store(Store("store-2", "Evanston"))
    repository.create_sku(Sku("sku-1", "Whole Milk"))
    repository.create_sku(Sku("sku-2", "Oat Milk"))
    repository.adjust_inventory(InventoryAdjustment("seed-1", "store-1", "sku-1", 12, "seed"))
    return repository


def add_sensor(
    repository: InMemoryRetailRepository,
    readings: Sequence[tuple[int, object]],
    *,
    device_id: str = "sensor-1",
    status: DeviceStatus = DeviceStatus.ACTIVE,
) -> None:
    repository.create_device(
        Device(
            device_id=device_id,
            store_id="store-1",
            device_type=DeviceType.TEMPERATURE_SENSOR,
            display_name="Dairy case",
            status=status,
        )
    )
    for minutes_ago, value in readings:
        repository.record_device_event(
            DeviceEvent(
                event_id=f"{device_id}-{minutes_ago}",
                device_id=device_id,
                event_type="temperature_reading",
                observed_at=NOW - timedelta(minutes=minutes_ago),
                payload={"temperature_c": value},
            )
        )


# --- tools -----------------------------------------------------------------------------


def test_every_tool_schema_meets_openai_strict_rules() -> None:
    gateway = ToolGateway(seeded_repository(), embedder=HashingEmbeddingProvider())

    def check(node: object) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for key in ("default", "minLength", "maxLength", "title"):
                assert key not in node
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)

    definitions = {definition.name: definition for definition in gateway.definitions}
    for definition in definitions.values():
        check(definition.parameters)

    set_price = definitions["set_price"].parameters["properties"]
    assert isinstance(set_price, dict)
    assert "request_id" not in set_price
    assert {"type": "null"} in set_price["currency"]["anyOf"]
    assert {"find_stores", "find_skus", "search_knowledge", "review_store_health"} <= set(
        definitions
    )


def test_discovery_tools_resolve_names_to_ids() -> None:
    gateway = ToolGateway(seeded_repository())

    stores = gateway.execute(ToolInvocation("c1", "find_stores", {"query": "loop"}))
    skus = gateway.execute(ToolInvocation("c2", "find_skus", {"query": "MILK"}))
    nothing = gateway.execute(ToolInvocation("c3", "find_stores", {"query": "dallas"}))

    assert stores.output == {
        "stores": [{"store_id": "store-1", "name": "Chicago Loop"}],
        "count": 1,
    }
    assert skus.output is not None and skus.output["count"] == 2
    assert nothing.output is not None and "hint" in nothing.output


def test_not_found_errors_tell_the_model_how_to_recover() -> None:
    gateway = ToolGateway(seeded_repository())

    result = gateway.execute(
        ToolInvocation("c1", "get_inventory", {"store_id": "loop", "sku": "milk"})
    )

    assert result.status is ToolStatus.ERROR
    assert result.error is not None and "find_stores" in result.error


def test_server_generates_idempotency_keys_for_writes() -> None:
    repository = seeded_repository()
    gateway = ToolGateway(repository)
    arguments: dict[str, object] = {
        "store_id": "store-1",
        "category": "refrigeration",
        "priority": "critical",
        "summary": "Dairy case above 5 C",
    }

    first = gateway.execute(ToolInvocation("call-1", "create_work_order", arguments, scope="c-1"))
    replay = gateway.execute(ToolInvocation("call-1", "create_work_order", arguments, scope="c-1"))
    other = gateway.execute(ToolInvocation("call-2", "create_work_order", arguments, scope="c-1"))

    assert first.status is ToolStatus.SUCCESS
    assert first.output == replay.output
    assert other.output is not None and first.output is not None
    assert other.output["ticket_id"] != first.output["ticket_id"]


def test_null_optional_arguments_are_accepted_and_currency_defaults_to_usd() -> None:
    repository = seeded_repository()
    gateway = ToolGateway(repository)

    pending = gateway.execute(
        ToolInvocation(
            "call-price",
            "set_price",
            {
                "store_id": "store-1",
                "sku": "sku-1",
                "new_price": "3.49",
                "reason": "promotion",
                "currency": None,
            },
        )
    )

    assert pending.status is ToolStatus.APPROVAL_REQUIRED
    assert pending.output is not None
    assert "3.49 USD" in str(pending.output["summary"])
    assert pending.approval_id is not None
    executed = gateway.decide_and_execute(
        pending.approval_id,
        approved=True,
        actor_id="pricing-1",
        actor_role=ActorRole.PRICING_LEAD,
    )
    price = repository.get_price("store-1", "sku-1")
    assert executed.result is not None and price is not None and price.currency == "USD"


def test_search_knowledge_tool_returns_citable_evidence() -> None:
    repository = seeded_repository()
    embedder = HashingEmbeddingProvider()
    ingest_knowledge_manifest(repository, embedder, KNOWLEDGE_MANIFEST)
    gateway = ToolGateway(repository, embedder=embedder)

    result = gateway.execute(
        ToolInvocation("k1", "search_knowledge", {"query": "high temperature alarm dairy"})
    )

    assert result.status is ToolStatus.SUCCESS and result.output is not None
    results = result.output["results"]
    assert isinstance(results, list) and results
    assert gateway.retrieved_knowledge
    assert results[0]["evidence_id"] == gateway.retrieved_knowledge[0].citation


# --- patrol ----------------------------------------------------------------------------


def test_patrol_raises_p0_for_sustained_high_temperature() -> None:
    repository = seeded_repository()
    add_sensor(repository, [(0, 6.4), (8, 6.1), (16, 5.6), (30, 3.0)])

    findings = triage_stores(repository, now=NOW)

    assert [finding.priority for finding in findings] == [Priority.P0]
    finding = findings[0]
    assert finding.recommended == "open_work_order"
    assert len(finding.options) >= 2
    assert finding.evidence == ("sensor-1-0", "sensor-1-8", "sensor-1-16")
    assert "High-temperature alarm" in finding.reference


def test_patrol_asks_for_verification_before_escalating() -> None:
    repository = seeded_repository()
    add_sensor(repository, [(0, 4.6), (10, 3.2)])
    add_sensor(repository, [(0, 5.8), (5, 3.1)], device_id="sensor-2")

    findings = triage_stores(repository, now=NOW)

    assert [(finding.device_id, finding.priority) for finding in findings] == [
        ("sensor-1", Priority.P1),
        ("sensor-2", Priority.P1),
    ]
    assert all(finding.recommended == "verify" for finding in findings)


def test_patrol_flags_sensor_faults_stale_and_inactive_devices() -> None:
    device = Device(
        device_id="sensor-9",
        store_id="store-1",
        device_type=DeviceType.TEMPERATURE_SENSOR,
        display_name="Freezer",
    )
    impossible = DeviceEventRecord(
        "e1", "sensor-9", "temperature_reading", NOW, NOW, {"temperature_c": 999}
    )
    old = DeviceEventRecord(
        "e2",
        "sensor-9",
        "temperature_reading",
        NOW - timedelta(hours=5),
        NOW - timedelta(hours=5),
        {"temperature_c": 2.0},
    )
    inactive = Device(
        device_id="unit-1",
        store_id="store-1",
        device_type=DeviceType.REFRIGERATION_UNIT,
        display_name="Walk-in",
        status=DeviceStatus.MAINTENANCE,
    )

    fault = assess_device(device, [impossible], now=NOW)
    stale = assess_device(device, [old], now=NOW)
    status = assess_device(inactive, [], now=NOW)

    assert [(item.priority, item.recommended) for item in fault] == [
        (Priority.P1, "inspect_sensor")
    ]
    assert [item.priority for item in stale] == [Priority.P2]
    assert [item.priority for item in status] == [Priority.P2]
    assert "P2" in format_findings(status)


# --- chat --------------------------------------------------------------------------------


Step = Callable[[Sequence[ToolExecutionResult]], AgentTurn]


class _ScriptedSession:
    """Plays the model's scripted steps in order, across conversation turns."""

    def __init__(self, script: "_ScriptedModel") -> None:
        self._script = script

    def next_turn(self, tool_results: Sequence[ToolExecutionResult]) -> AgentTurn:
        step = self._script.steps[self._script.cursor]
        self._script.cursor += 1
        return step(tool_results)


class _ScriptedModel:
    name = "scripted_chat_agent"

    def __init__(self) -> None:
        self.steps: list[Step] = []
        self.cursor = 0
        self.histories: list[list[ConversationMessage]] = []
        self.questions: list[str] = []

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
        self.histories.append(list(history))
        self.questions.append(question)
        return _ScriptedSession(self)


def _call(name: str, arguments: dict[str, object], call_id: str) -> Step:
    def step(_: Sequence[ToolExecutionResult]) -> AgentTurn:
        return AgentTurn(tool_calls=(ToolInvocation(call_id, name, arguments),))

    return step


def _answer(text: str, *, cite_last: bool = True, insufficient: bool = False) -> Step:
    def step(results: Sequence[ToolExecutionResult]) -> AgentTurn:
        citations = [results[-1].citation] if cite_last and results else []
        return AgentTurn(
            answer=GeneratedCopilotAnswer(
                answer=text,
                citations=citations,
                insufficient_evidence=insufficient,
            )
        )

    return step


def chat_client(model: _ScriptedModel | None, repository: InMemoryRetailRepository) -> TestClient:
    return TestClient(
        create_app(
            repository,
            agent_model=model,
            authenticator=ApiKeyAuthenticator(KEYS),
            conversation_store=ConversationStore(),
        )
    )


def test_chat_without_key_answers_from_procedures_only() -> None:
    repository = seeded_repository()
    ingest_knowledge_manifest(repository, HashingEmbeddingProvider(), KNOWLEDGE_MANIFEST)
    client = chat_client(None, repository)

    response = client.post(
        "/copilot/chat",
        json={"message": "What should I do after a verified 15-minute high-temperature alarm?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "knowledge_only"
    assert body["status"] == "answered"
    assert body["conversation_id"].startswith("conv-")
    assert body["notice"]
    assert body["answer"]["citations"]


def test_chat_resolves_names_and_remembers_the_conversation() -> None:
    model = _ScriptedModel()
    model.steps = [
        _call("find_stores", {"query": "loop"}, "s1"),
        _call("get_inventory", {"store_id": "store-1", "sku": "sku-1"}, "s2"),
        _answer("Chicago Loop has 12 units of whole milk."),
        _call("get_price", {"store_id": "store-1", "sku": "sku-1"}, "s3"),
        _answer("There is no price on file for it.", cite_last=False, insufficient=True),
    ]
    client = chat_client(model, seeded_repository())
    headers = {"X-API-Key": "manager-key"}

    first = client.post(
        "/copilot/chat", json={"message": "How much milk at Loop?"}, headers=headers
    )
    conversation_id = first.json()["conversation_id"]
    second = client.post(
        "/copilot/chat",
        json={"message": "And its price?", "conversation_id": conversation_id},
        headers=headers,
    )

    assert first.json()["mode"] == "agent"
    assert first.json()["status"] == "answered"
    assert [item["name"] for item in first.json()["tool_results"]] == [
        "find_stores",
        "get_inventory",
    ]
    assert second.json()["status"] == "needs_more_info"
    assert model.histories[0] == []
    assert [message.role for message in model.histories[1]] == ["user", "assistant"]
    assert model.histories[1][1].content == "Chicago Loop has 12 units of whole milk."


def test_chat_conversations_belong_to_their_owner() -> None:
    model = _ScriptedModel()
    model.steps = [_answer("Hello.", cite_last=False, insufficient=True)]
    client = chat_client(model, seeded_repository())

    first = client.post(
        "/copilot/chat", json={"message": "hi"}, headers={"X-API-Key": "manager-key"}
    )
    stolen = client.post(
        "/copilot/chat",
        json={"message": "hi", "conversation_id": first.json()["conversation_id"]},
        headers={"X-API-Key": "pricing-key"},
    )
    bad_key = client.post("/copilot/chat", json={"message": "hi"}, headers={"X-API-Key": "nope"})

    assert stolen.status_code == 404
    assert bad_key.status_code == 401


def test_chat_waits_for_approval_and_reports_the_decision_next_turn() -> None:
    model = _ScriptedModel()
    model.steps = [
        _call(
            "set_price",
            {
                "store_id": "store-1",
                "sku": "sku-1",
                "new_price": "3.49",
                "reason": "weekend promotion",
                "currency": None,
            },
            "p1",
        ),
        _answer("The price change is waiting for a pricing lead."),
        _answer("Done.", cite_last=False, insufficient=True),
    ]
    repository = seeded_repository()
    client = chat_client(model, repository)
    manager = {"X-API-Key": "manager-key"}
    pricing = {"X-API-Key": "pricing-key"}

    first = client.post(
        "/copilot/chat", json={"message": "Put Loop milk at 3.49"}, headers=manager
    ).json()
    assert first["status"] == "needs_approval"
    [pending] = first["pending_approvals"]
    assert pending["approver_roles"] == ["admin", "pricing_lead"]
    assert repository.get_price("store-1", "sku-1") is None

    listed = client.get("/approvals", headers=pricing).json()
    operator_view = client.get("/approvals", headers={"X-API-Key": "operator-key"}).json()
    assert [item["approval_id"] for item in listed] == [pending["approval_id"]]
    assert "3.49 USD" in listed[0]["summary"]
    assert operator_view == []

    decided = client.post(
        f"/approvals/{pending['approval_id']}/decision",
        json={"approved": True},
        headers=pricing,
    )
    assert decided.json()["status"] == "executed"

    second = client.post(
        "/copilot/chat",
        json={"message": "Did it go through?", "conversation_id": first["conversation_id"]},
        headers=manager,
    ).json()
    assert second["pending_approvals"] == []
    assert len(second["approval_updates"]) == 1
    assert second["approval_updates"][0].startswith("Approved by pricing-1")
    assert "UPDATES SINCE YOUR LAST REPLY" in model.questions[1]


def test_chat_failure_keeps_partial_tool_results() -> None:
    model = _ScriptedModel()
    model.steps = [
        _call("get_inventory", {"store_id": "store-1", "sku": "sku-1"}, f"loop-{index}")
        for index in range(6)
    ]
    client = chat_client(model, seeded_repository())

    body = client.post(
        "/copilot/chat", json={"message": "loop forever"}, headers={"X-API-Key": "manager-key"}
    ).json()

    assert body["status"] == "failed"
    assert body["answer"] is None
    assert len(body["tool_results"]) == 6
    assert "could not finish" in body["message"]


def test_inbox_combines_patrol_findings_and_approvals_by_role() -> None:
    repository = seeded_repository()
    now = datetime.now(UTC)
    repository.create_device(
        Device(
            device_id="sensor-1",
            store_id="store-1",
            device_type=DeviceType.TEMPERATURE_SENSOR,
            display_name="Dairy case",
        )
    )
    for minutes_ago, value in [(0, 6.5), (20, 6.0)]:
        repository.record_device_event(
            DeviceEvent(
                event_id=f"e-{minutes_ago}",
                device_id="sensor-1",
                event_type="temperature_reading",
                observed_at=now - timedelta(minutes=minutes_ago),
                payload={"temperature_c": value},
            )
        )
    ToolGateway(repository).execute(
        ToolInvocation(
            "p1",
            "set_price",
            {"store_id": "store-1", "sku": "sku-1", "new_price": "2.99", "reason": "promo"},
        )
    )
    client = chat_client(None, repository)

    pricing = client.get("/copilot/inbox", headers={"X-API-Key": "pricing-key"}).json()
    manager = client.get("/copilot/inbox", headers={"X-API-Key": "manager-key"}).json()
    anonymous = client.get("/copilot/inbox")

    assert [item["kind"] for item in pricing["items"]] == ["finding", "approval"]
    assert pricing["items"][0]["priority"] == "P0"
    assert pricing["counts"] == {"P0": 1, "P1": 1, "P2": 0}
    assert [item["kind"] for item in manager["items"]] == ["finding"]
    assert anonymous.status_code == 401


def test_conversation_store_trims_history_and_expires() -> None:
    clock = [0.0]
    store = ConversationStore(maximum_messages=4, time_to_live_seconds=10, clock=lambda: clock[0])
    conversation = store.open(None, "manager-1")
    for index in range(3):
        store.record(conversation, f"q{index}", f"a{index}")

    assert [message.content for message in conversation.messages] == ["q1", "a1", "q2", "a2"]
    clock[0] = 100.0
    with pytest.raises(ConversationNotFoundError):
        store.open(conversation.conversation_id, "manager-1")


def test_chat_service_without_model_needs_no_principal() -> None:
    repository = seeded_repository()
    embedder = HashingEmbeddingProvider()
    service = ChatService(
        repository,
        embedder,
        ExtractiveAnswerGenerator(),
        None,
        ConversationStore(),
    )

    result = service.chat("anything about unicorns", principal=None)

    assert result.status.value == "needs_more_info"
    assert result.mode.value == "knowledge_only"


# --- CLI ---------------------------------------------------------------------------------


def test_chat_cli_keeps_the_conversation_and_shows_approvals() -> None:
    calls: list[tuple[str, str, dict[str, object] | None]] = []

    def fake_call(
        method: str, path: str, body: dict[str, object] | None
    ) -> dict[str, object] | list[object]:
        calls.append((method, path, body))
        if path == "/copilot/chat":
            return {
                "conversation_id": "conv-1",
                "status": "needs_approval",
                "message": "Waiting for a pricing lead.",
                "answer": None,
                "pending_approvals": [
                    {
                        "approval_id": "approval-1",
                        "summary": "Set the price",
                        "approver_roles": ["pricing_lead"],
                    }
                ],
                "approval_updates": [],
                "notice": None,
            }
        return {"status": "executed"}

    out = io.StringIO()
    code = run_chat(
        fake_call,
        stdin=io.StringIO("set milk to 3.49\nagain\n/approve approval-1\n/quit\n"),
        stdout=out,
    )

    assert code == 0
    assert calls[0][2] == {"message": "set milk to 3.49"}
    assert calls[1][2] == {"message": "again", "conversation_id": "conv-1"}
    assert calls[2] == ("POST", "/approvals/approval-1/decision", {"approved": True})
    assert "waiting for pricing_lead" in out.getvalue()
