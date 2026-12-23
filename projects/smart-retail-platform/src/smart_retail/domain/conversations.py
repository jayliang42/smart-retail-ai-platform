"""Copilot conversation state shared by the chat service and the repositories."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Literal


@dataclass(frozen=True, slots=True)
class ConversationMessage:
    """One earlier message in a Copilot conversation, replayed to the model as context."""

    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class Conversation:
    """An immutable copy of the stored state; every change goes through the repository."""

    conversation_id: str
    owner: str
    updated_at: datetime
    messages: tuple[ConversationMessage, ...] = ()
    pending_approval_ids: tuple[str, ...] = ()

    def with_changes(
        self,
        *,
        updated_at: datetime,
        maximum_messages: int,
        messages: Sequence[ConversationMessage] = (),
        settled_approval_ids: Sequence[str] = (),
        requested_approval_ids: Sequence[str] = (),
    ) -> "Conversation":
        """Add to the newest state instead of replacing it, so parallel turns both survive."""

        kept = [item for item in self.pending_approval_ids if item not in settled_approval_ids]
        return replace(
            self,
            updated_at=updated_at,
            messages=(*self.messages, *messages)[-maximum_messages:],
            pending_approval_ids=tuple(dict.fromkeys((*kept, *requested_approval_ids))),
        )
