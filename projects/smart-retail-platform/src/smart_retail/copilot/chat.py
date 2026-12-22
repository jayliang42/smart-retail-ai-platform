"""Conversational front door for the Copilot.

One endpoint, one status field. A person sends a message (optionally with the conversation ID
from the previous reply) and gets back an answer plus a status that says what happens next:

* ``answered``: nothing else is needed.
* ``needs_approval``: a high-risk write is waiting for an approver; see ``pending_approvals``.
* ``needs_more_info``: the evidence was insufficient or the agent asked a question.
* ``failed``: the turn could not finish; tool results gathered before the failure are kept.

When no model is configured, or the caller has no API key, the same endpoint answers from the
knowledge base only (``knowledge_only`` mode) instead of failing.
"""

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from uuid import uuid4

from smart_retail.copilot.agent import (
    AgentModel,
    AgentModelUnavailableError,
    AgentProtocolError,
    AgentRunner,
    AgentStepLimitError,
    AgentTelemetry,
    ModelCostRates,
)
from smart_retail.copilot.generators import AnswerGenerator
from smart_retail.copilot.models import ConversationMessage, CopilotAnswer
from smart_retail.copilot.service import CopilotService, GroundingError
from smart_retail.copilot.tools import (
    ToolExecutionResult,
    ToolStatus,
    approver_roles,
    describe_approval,
)
from smart_retail.domain import ApprovalRequest, ApprovalStatus
from smart_retail.knowledge.embedding import EmbeddingProvider
from smart_retail.repositories.base import RetailRepository
from smart_retail.security import Principal

_UNDECIDED = frozenset(
    {ApprovalStatus.PENDING, ApprovalStatus.APPROVED, ApprovalStatus.EXECUTING}
)


class ChatMode(StrEnum):
    AGENT = "agent"
    KNOWLEDGE_ONLY = "knowledge_only"


class ChatStatus(StrEnum):
    ANSWERED = "answered"
    NEEDS_APPROVAL = "needs_approval"
    NEEDS_MORE_INFO = "needs_more_info"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class PendingApproval:
    approval_id: str
    summary: str
    status: ApprovalStatus
    approver_roles: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ChatResult:
    conversation_id: str
    mode: ChatMode
    status: ChatStatus
    answer: CopilotAnswer | None
    message: str
    pending_approvals: tuple[PendingApproval, ...]
    approval_updates: tuple[str, ...]
    tool_results: tuple[ToolExecutionResult, ...]
    telemetry: AgentTelemetry | None
    notice: str | None


class ConversationNotFoundError(LookupError):
    """Raised when a conversation ID is unknown, expired or owned by someone else."""


@dataclass(slots=True)
class Conversation:
    conversation_id: str
    owner: str
    updated_at: float
    messages: list[ConversationMessage] = field(default_factory=list)
    pending_approval_ids: list[str] = field(default_factory=list)


class ConversationStore:
    """Bounded, process-local conversation memory.

    Suitable for a single API instance. A multi-instance deployment should move this behind the
    repository boundary (see the redesign plan).
    """

    def __init__(
        self,
        *,
        maximum_conversations: int = 500,
        maximum_messages: int = 20,
        time_to_live_seconds: float = 12 * 3600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if maximum_conversations < 1 or maximum_messages < 2 or time_to_live_seconds <= 0:
            raise ValueError("conversation limits must be positive")
        self._maximum_conversations = maximum_conversations
        self._maximum_messages = maximum_messages
        self._time_to_live = time_to_live_seconds
        self._clock = clock
        self._conversations: OrderedDict[str, Conversation] = OrderedDict()
        self._lock = threading.Lock()

    def open(self, conversation_id: str | None, owner: str) -> Conversation:
        with self._lock:
            self._expire()
            if conversation_id is None:
                conversation = Conversation(f"conv-{uuid4().hex}", owner, self._clock())
                self._conversations[conversation.conversation_id] = conversation
                while len(self._conversations) > self._maximum_conversations:
                    self._conversations.popitem(last=False)
                return conversation
            conversation = self._conversations.get(conversation_id)
            if conversation is None or conversation.owner != owner:
                raise ConversationNotFoundError(
                    "conversation not found or expired; send the message without "
                    "conversation_id to start a new one"
                )
            self._conversations.move_to_end(conversation_id)
            return conversation

    def record(
        self,
        conversation: Conversation,
        user_message: str,
        assistant_message: str,
    ) -> None:
        with self._lock:
            conversation.messages.extend(
                (
                    ConversationMessage("user", user_message),
                    ConversationMessage("assistant", assistant_message),
                )
            )
            del conversation.messages[: -self._maximum_messages]
            conversation.updated_at = self._clock()

    def _expire(self) -> None:
        cutoff = self._clock() - self._time_to_live
        for key in [key for key, item in self._conversations.items() if item.updated_at < cutoff]:
            del self._conversations[key]


class ChatService:
    def __init__(
        self,
        repository: RetailRepository,
        embedder: EmbeddingProvider,
        answer_generator: AnswerGenerator,
        model: AgentModel | None,
        conversations: ConversationStore,
        *,
        cost_rates: ModelCostRates | None = None,
    ) -> None:
        self._repository = repository
        self._embedder = embedder
        self._answer_generator = answer_generator
        self._model = model
        self._conversations = conversations
        self._cost_rates = cost_rates

    def chat(
        self,
        message: str,
        *,
        principal: Principal | None,
        conversation_id: str | None = None,
        top_k: int = 5,
    ) -> ChatResult:
        owner = principal.actor_id if principal else "anonymous"
        conversation = self._conversations.open(conversation_id, owner)
        updates = self._approval_updates(conversation)

        if self._model is None or principal is None:
            result = self._knowledge_only(conversation, message, updates, principal, top_k)
        else:
            result = self._agent_turn(conversation, message, updates, principal, self._model, top_k)
        self._conversations.record(conversation, message, result.message)
        return result

    def _knowledge_only(
        self,
        conversation: Conversation,
        message: str,
        updates: Sequence[str],
        principal: Principal | None,
        top_k: int,
    ) -> ChatResult:
        notice = (
            "Answering from the operating procedures only. Send X-API-Key to look up live "
            "store data, check device health or request changes."
            if principal is None and self._model is not None
            else "Answering from the operating procedures only. Configure OPENAI_API_KEY or "
            "ANTHROPIC_API_KEY to let the Copilot look up live store data and request changes."
        )
        try:
            answer = CopilotService(self._repository, self._embedder, self._answer_generator).ask(
                message,
                top_k=top_k,
            )
        except GroundingError as error:
            return self._failed(conversation, ChatMode.KNOWLEDGE_ONLY, str(error), [], updates)
        return ChatResult(
            conversation_id=conversation.conversation_id,
            mode=ChatMode.KNOWLEDGE_ONLY,
            status=(
                ChatStatus.NEEDS_MORE_INFO if answer.insufficient_evidence else ChatStatus.ANSWERED
            ),
            answer=answer,
            message=answer.answer,
            pending_approvals=self._pending(conversation),
            approval_updates=tuple(updates),
            tool_results=(),
            telemetry=None,
            notice=notice,
        )

    def _agent_turn(
        self,
        conversation: Conversation,
        message: str,
        updates: Sequence[str],
        principal: Principal,
        model: AgentModel,
        top_k: int,
    ) -> ChatResult:
        prompt = message
        if updates:
            update_lines = "\n".join(f"- {update}" for update in updates)
            prompt = (
                f"UPDATES SINCE YOUR LAST REPLY\n{update_lines}\n\nUSER MESSAGE\n{message}"
            )
        partial: list[ToolExecutionResult] = []
        try:
            run = AgentRunner(
                self._repository,
                self._embedder,
                model,
                cost_rates=self._cost_rates,
            ).run(
                prompt,
                requester=principal.actor_id,
                top_k=top_k,
                history=conversation.messages,
                scope=conversation.conversation_id,
                retrieval_query=message,
                partial_results=partial,
            )
        except (
            GroundingError,
            AgentModelUnavailableError,
            AgentProtocolError,
            AgentStepLimitError,
        ) as error:
            self._remember_approvals(conversation, partial)
            return self._failed(conversation, ChatMode.AGENT, str(error), partial, updates)

        self._remember_approvals(conversation, run.tool_results)
        waiting = any(
            result.status is ToolStatus.APPROVAL_REQUIRED for result in run.tool_results
        )
        if waiting:
            status = ChatStatus.NEEDS_APPROVAL
        elif run.answer.insufficient_evidence:
            status = ChatStatus.NEEDS_MORE_INFO
        else:
            status = ChatStatus.ANSWERED
        return ChatResult(
            conversation_id=conversation.conversation_id,
            mode=ChatMode.AGENT,
            status=status,
            answer=run.answer,
            message=run.answer.answer,
            pending_approvals=self._pending(conversation),
            approval_updates=tuple(updates),
            tool_results=run.tool_results,
            telemetry=run.telemetry,
            notice=None,
        )

    def _failed(
        self,
        conversation: Conversation,
        mode: ChatMode,
        reason: str,
        tool_results: Sequence[ToolExecutionResult],
        updates: Sequence[str],
    ) -> ChatResult:
        done = [result for result in tool_results if result.status is ToolStatus.SUCCESS]
        message = "I could not finish this request: " + reason
        if done:
            message += f" ({len(done)} lookups or actions completed before the failure.)"
        return ChatResult(
            conversation_id=conversation.conversation_id,
            mode=mode,
            status=ChatStatus.FAILED,
            answer=None,
            message=message,
            pending_approvals=self._pending(conversation),
            approval_updates=tuple(updates),
            tool_results=tuple(tool_results),
            telemetry=None,
            notice=None,
        )

    def _remember_approvals(
        self,
        conversation: Conversation,
        tool_results: Sequence[ToolExecutionResult],
    ) -> None:
        for result in tool_results:
            if (
                result.approval_id is not None
                and result.approval_id not in conversation.pending_approval_ids
            ):
                conversation.pending_approval_ids.append(result.approval_id)

    def _approval_updates(self, conversation: Conversation) -> list[str]:
        """Report approvals decided since the last turn, so the agent can carry on."""

        updates: list[str] = []
        still_pending: list[str] = []
        for approval_id in conversation.pending_approval_ids:
            approval = self._repository.get_approval(approval_id)
            if approval is None:
                continue
            if approval.status in _UNDECIDED:
                still_pending.append(approval_id)
                continue
            updates.append(_describe_outcome(approval))
        conversation.pending_approval_ids[:] = still_pending
        return updates

    def _pending(self, conversation: Conversation) -> tuple[PendingApproval, ...]:
        pending: list[PendingApproval] = []
        for approval_id in conversation.pending_approval_ids:
            approval = self._repository.get_approval(approval_id)
            if approval is None:
                continue
            pending.append(
                PendingApproval(
                    approval_id=approval.approval_id,
                    summary=describe_approval(approval),
                    status=approval.status,
                    approver_roles=tuple(
                        role.value for role in approver_roles(approval.tool_name)
                    ),
                )
            )
        return tuple(pending)


def _describe_outcome(approval: ApprovalRequest) -> str:
    summary = describe_approval(approval)
    decided_by = f"{approval.decided_by} ({approval.decided_role})" if approval.decided_by else ""
    if approval.status is ApprovalStatus.EXECUTED:
        return f"Approved by {decided_by} and applied: {summary}."
    if approval.status is ApprovalStatus.REJECTED:
        return f"Rejected by {decided_by}, nothing changed: {summary}."
    return f"Approved by {decided_by} but failed with '{approval.error}': {summary}."
