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

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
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
from smart_retail.copilot.models import CopilotAnswer
from smart_retail.copilot.service import CopilotService, GroundingError
from smart_retail.copilot.tools import (
    ToolExecutionResult,
    ToolStatus,
    approver_roles,
    describe_approval,
)
from smart_retail.domain import (
    ApprovalRequest,
    ApprovalStatus,
    Conversation,
    ConversationMessage,
)
from smart_retail.knowledge.embedding import EmbeddingProvider
from smart_retail.observability import current_request_id
from smart_retail.repositories.base import RetailRepository, StorageUnavailableError
from smart_retail.security import Principal

logger = logging.getLogger(__name__)

_NOT_SAVED = (
    "This turn could not be saved to the conversation, so later messages will not remember it. "
    "Any change or request it reports was made; do not send it again."
)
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


class ConversationStore:
    """Conversation limits and lifetime; the repository keeps the data.

    With PostgreSQL, conversations survive a restart and any API instance can continue them. With
    the in-memory repository they live in this process only.

    Nothing is held between ``open`` and ``record``: a turn works on a copy while the model runs,
    then adds its messages to the newest stored state. Parallel turns on one conversation do not
    see each other, and are kept in the order they finish.
    """

    def __init__(
        self,
        repository: RetailRepository,
        *,
        maximum_conversations_per_owner: int = 500,
        maximum_messages: int = 20,
        time_to_live: timedelta = timedelta(hours=12),
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        if (
            maximum_conversations_per_owner < 1
            or maximum_messages < 2
            or time_to_live <= timedelta(0)
        ):
            raise ValueError("conversation limits must be positive")
        self._repository = repository
        # Per owner, so callers without a key, who share one owner, cannot push out the
        # conversations of authenticated users.
        self._maximum_conversations_per_owner = maximum_conversations_per_owner
        self._maximum_messages = maximum_messages
        self._time_to_live = time_to_live
        self._clock = clock

    def open(self, conversation_id: str | None, owner: str) -> Conversation:
        now = self._clock()
        active_since = now - self._time_to_live
        if conversation_id is None:
            conversation = Conversation(f"conv-{uuid4().hex}", owner, now)
            self._repository.create_conversation(
                conversation,
                active_since=active_since,
                maximum_per_owner=self._maximum_conversations_per_owner,
            )
            return conversation
        opened = self._repository.open_conversation(
            conversation_id, owner, active_since=active_since, now=now
        )
        if opened is None:
            raise ConversationNotFoundError(
                "conversation not found or expired; send the message without "
                "conversation_id to start a new one"
            )
        return opened

    def record(
        self,
        conversation: Conversation,
        user_message: str,
        assistant_message: str,
        *,
        settled_approval_ids: Sequence[str] = (),
        requested_approval_ids: Sequence[str] = (),
    ) -> Conversation:
        """Save a finished turn in one step and return the newest state."""

        return self._update(
            conversation,
            messages=(
                ConversationMessage("user", user_message),
                ConversationMessage("assistant", assistant_message),
            ),
            settled_approval_ids=settled_approval_ids,
            requested_approval_ids=requested_approval_ids,
        )

    def track_approval(self, conversation: Conversation, approval_id: str) -> Conversation:
        """Save a requested approval at once, in case the turn never finishes.

        Returns the caller's copy with the approval added, not the newest state.
        """

        self._update(conversation, requested_approval_ids=(approval_id,))
        pending = dict.fromkeys((*conversation.pending_approval_ids, approval_id))
        return replace(conversation, pending_approval_ids=tuple(pending))

    def _update(
        self,
        conversation: Conversation,
        *,
        messages: Sequence[ConversationMessage] = (),
        settled_approval_ids: Sequence[str] = (),
        requested_approval_ids: Sequence[str] = (),
    ) -> Conversation:
        now = self._clock()
        return self._repository.update_conversation(
            conversation,
            lambda stored: stored.with_changes(
                updated_at=now,
                maximum_messages=self._maximum_messages,
                messages=messages,
                settled_approval_ids=settled_approval_ids,
                requested_approval_ids=requested_approval_ids,
            ),
        )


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
        updates, settled, waiting = self._approval_updates(conversation)
        unsaved: list[str] = []

        def track_approval(tool_result: ToolExecutionResult) -> None:
            nonlocal conversation
            approval_id = tool_result.approval_id
            if approval_id is None:
                return
            # Asked for again in this turn, so its outcome is news once more.
            if approval_id in settled:
                settled.remove(approval_id)
            try:
                conversation = self._conversations.track_approval(conversation, approval_id)
            except StorageUnavailableError as error:
                _log_storage_failure("track_approval", conversation, error)
                unsaved.append(approval_id)

        if self._model is None or principal is None:
            result = self._knowledge_only(conversation, message, updates, principal, top_k)
        else:
            result = self._agent_turn(
                conversation, message, updates, principal, self._model, top_k, track_approval
            )
        # Reported outcomes are only dropped here, with the finished turn: if the process dies
        # before this, the next turn reports them again.
        try:
            recorded = self._conversations.record(
                conversation,
                message,
                result.message,
                settled_approval_ids=settled,
                # Only those not saved yet: a parallel turn may already have reported the others.
                requested_approval_ids=unsaved,
            )
        except StorageUnavailableError as error:
            # The turn may already have changed something, so failing it here would invite a
            # retry that does it twice. Saving again is no better: the first try may have worked.
            _log_storage_failure("record", conversation, error)
            return replace(
                result,
                pending_approvals=_known_pending(waiting, result.tool_results),
                notice=f"{result.notice} {_NOT_SAVED}" if result.notice else _NOT_SAVED,
            )
        try:
            pending = self._pending(recorded.pending_approval_ids)
        except StorageUnavailableError as error:
            _log_storage_failure("list_pending", conversation, error)
            pending = _known_pending(waiting, result.tool_results)
        return replace(result, pending_approvals=pending)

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
            pending_approvals=(),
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
        track_approval: Callable[[ToolExecutionResult], None],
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
                on_tool_result=track_approval,
            )
        except (
            GroundingError,
            AgentModelUnavailableError,
            AgentProtocolError,
            AgentStepLimitError,
        ) as error:
            return self._failed(conversation, ChatMode.AGENT, str(error), partial, updates)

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
            pending_approvals=(),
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
            pending_approvals=(),
            approval_updates=tuple(updates),
            tool_results=tuple(tool_results),
            telemetry=None,
            notice=None,
        )

    def _approval_updates(
        self, conversation: Conversation
    ) -> tuple[list[str], list[str], tuple[PendingApproval, ...]]:
        """Describe approvals decided since the last turn, so the agent can carry on.

        Also returns the IDs that need no more tracking once this turn is recorded, and the
        approvals still waiting.
        """

        updates: list[str] = []
        settled: list[str] = []
        waiting: list[PendingApproval] = []
        for approval_id in conversation.pending_approval_ids:
            approval = self._repository.get_approval(approval_id)
            if approval is not None and approval.status in _UNDECIDED:
                waiting.append(_pending_approval(approval))
                continue
            settled.append(approval_id)
            if approval is not None:
                updates.append(_describe_outcome(approval))
        return updates, settled, tuple(waiting)

    def _pending(self, approval_ids: Sequence[str]) -> tuple[PendingApproval, ...]:
        approvals = (self._repository.get_approval(approval_id) for approval_id in approval_ids)
        return tuple(_pending_approval(item) for item in approvals if item is not None)


def _pending_approval(approval: ApprovalRequest) -> PendingApproval:
    return PendingApproval(
        approval_id=approval.approval_id,
        summary=describe_approval(approval),
        status=approval.status,
        approver_roles=tuple(role.value for role in approver_roles(approval.tool_name)),
    )


def _known_pending(
    waiting: Sequence[PendingApproval], tool_results: Sequence[ToolExecutionResult]
) -> tuple[PendingApproval, ...]:
    """What this turn already knows is pending, for when the storage cannot be read."""

    known = {item.approval_id: item for item in waiting}
    for result in tool_results:
        if result.approval_id is not None and result.approval_id not in known:
            known[result.approval_id] = PendingApproval(
                approval_id=result.approval_id,
                summary=str((result.output or {}).get("summary", result.name)),
                status=ApprovalStatus.PENDING,
                approver_roles=tuple(role.value for role in approver_roles(result.name)),
            )
    return tuple(known.values())


def _log_storage_failure(step: str, conversation: Conversation, error: Exception) -> None:
    logger.error(
        json.dumps(
            {
                "event": "copilot_conversation_storage_failed",
                "request_id": current_request_id(),
                "conversation_id": conversation.conversation_id,
                "step": step,
                "error_type": type(error.__cause__ or error).__name__,
            },
            sort_keys=True,
        )
    )


def _describe_outcome(approval: ApprovalRequest) -> str:
    summary = describe_approval(approval)
    decided_by = f"{approval.decided_by} ({approval.decided_role})" if approval.decided_by else ""
    if approval.status is ApprovalStatus.EXECUTED:
        return f"Approved by {decided_by} and applied: {summary}."
    if approval.status is ApprovalStatus.REJECTED:
        return f"Rejected by {decided_by}, nothing changed: {summary}."
    return f"Approved by {decided_by} but failed with '{approval.error}': {summary}."
