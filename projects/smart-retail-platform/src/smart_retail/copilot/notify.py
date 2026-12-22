"""Push new patrol findings to a chat webhook, once each.

A patrol that only sets an exit code relies on someone reading the scheduler's logs. This
module posts new findings at or above a chosen priority to an incoming webhook (Slack,
Microsoft Teams workflows and most chat tools accept ``{"text": ...}``). With a state file,
each finding is sent once, so a patrol scheduled every few minutes does not repeat itself
while a case stays warm.
"""

import json
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from urllib.parse import urlparse

from smart_retail.copilot.triage import Priority, TriageFinding

PostJson = Callable[[str, bytes], None]
_RANK = {Priority.P0: 0, Priority.P1: 1, Priority.P2: 2}
MAX_REMEMBERED = 2_000
MAX_LISTED = 10


class NotificationError(RuntimeError):
    """The webhook could not be reached or refused the message."""


def _post_json(url: str, body: bytes) -> None:
    request = urllib.request.Request(
        url,
        data=body,
        headers={"content-type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            response.read()
    except OSError as error:
        raise NotificationError(f"webhook request failed: {error}") from error


class PatrolNotifier:
    def __init__(
        self,
        webhook_url: str,
        *,
        minimum_priority: Priority = Priority.P0,
        state_path: Path | None = None,
        post: PostJson = _post_json,
    ) -> None:
        if urlparse(webhook_url).scheme not in {"https", "http"}:
            raise ValueError("the webhook URL must start with https:// or http://")
        self._url = webhook_url
        self._minimum = minimum_priority
        self._state_path = state_path
        self._post = post

    def notify(self, findings: Sequence[TriageFinding]) -> list[TriageFinding]:
        """Send the findings not sent before; return the ones that were sent."""

        sent_before = self._load_state()
        fresh = [
            finding
            for finding in findings
            if _RANK[finding.priority] <= _RANK[self._minimum]
            and finding.finding_id not in sent_before
        ]
        if not fresh:
            return []
        body = json.dumps({"text": format_message(fresh)}).encode()
        self._post(self._url, body)
        self._save_state([*sent_before, *(finding.finding_id for finding in fresh)])
        return fresh

    def _load_state(self) -> list[str]:
        if self._state_path is None or not self._state_path.exists():
            return []
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(raw, list):
            return []
        return [item for item in raw if isinstance(item, str)]

    def _save_state(self, finding_ids: Sequence[str]) -> None:
        if self._state_path is None:
            return
        kept = list(dict.fromkeys(finding_ids))[-MAX_REMEMBERED:]
        temporary = self._state_path.with_suffix(self._state_path.suffix + ".tmp")
        temporary.write_text(json.dumps(kept), encoding="utf-8")
        temporary.replace(self._state_path)


def format_message(findings: Sequence[TriageFinding]) -> str:
    counts = {priority: 0 for priority in Priority}
    for finding in findings:
        counts[finding.priority] += 1
    summary = ", ".join(
        f"{count} {priority.value}" for priority, count in counts.items() if count
    )
    lines = [f"Store patrol: {summary} new"]
    for finding in findings[:MAX_LISTED]:
        recommended = next(
            (option.label for option in finding.options if option.key == finding.recommended),
            finding.recommended,
        )
        lines.append(f"[{finding.priority.value}] {finding.title}")
        lines.append(f"    Recommended: {recommended} ({finding.reference})")
    if len(findings) > MAX_LISTED:
        remaining = len(findings) - MAX_LISTED
        lines.append(f"...and {remaining} more. Run smart-retail-patrol to see all.")
    return "\n".join(lines)
