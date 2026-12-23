"""Command-line entry points: an interactive chat client and a schedulable store patrol.

``smart-retail-chat`` talks to a running API, so nobody has to hand-write curl and JSON:

    SMART_RETAIL_URL=http://localhost:8000 SMART_RETAIL_API_KEY=... smart-retail-chat

``smart-retail-patrol`` runs the rule-based store patrol against the database and prints
prioritised findings. Put it in cron or a scheduled job; ``--fail-on-p0`` makes it exit with
status 2 when something urgent is found, and ``--notify-url`` (or
``SMART_RETAIL_PATROL_WEBHOOK_URL``) posts new findings to a chat webhook.
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TextIO, cast

from pydantic_core import to_jsonable_python

from smart_retail.copilot.notify import NotificationError, PatrolNotifier
from smart_retail.copilot.triage import Priority, TriageFinding, triage_stores

HttpCall = Callable[[str, str, dict[str, object] | None], dict[str, object] | list[object]]

_HELP = """Commands:
  /inbox           what needs you now (patrol findings and approvals you can decide)
  /pending         approvals waiting for your role
  /approve ID      approve and apply a pending change
  /reject ID       reject a pending change
  /new             start a new conversation
  /quit            leave
Anything else is sent to the Copilot."""


def _http_client(base_url: str, api_key: str | None) -> HttpCall:
    def call(
        method: str,
        path: str,
        body: dict[str, object] | None,
    ) -> dict[str, object] | list[object]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(f"{base_url.rstrip('/')}{path}", data=data, method=method)
        request.add_header("content-type", "application/json")
        if api_key:
            request.add_header("X-API-Key", api_key)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return cast(dict[str, object] | list[object], json.loads(response.read()))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {error.code}: {detail}") from error

    return call


def run_chat(
    call: HttpCall,
    *,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
) -> int:
    conversation_id: str | None = None
    print("Store Operations Copilot. Type /help for commands.", file=stdout)
    while True:
        print("> ", end="", file=stdout, flush=True)
        line = stdin.readline()
        if not line:
            return 0
        text = line.strip()
        if not text:
            continue
        try:
            if text in {"/quit", "/exit"}:
                return 0
            if text == "/help":
                print(_HELP, file=stdout)
            elif text == "/new":
                conversation_id = None
                print("Started a new conversation.", file=stdout)
            elif text == "/pending":
                _print_approvals(cast(list[object], call("GET", "/approvals", None)), stdout)
            elif text == "/inbox":
                _print_inbox(cast(dict[str, object], call("GET", "/copilot/inbox", None)), stdout)
            elif text.startswith(("/approve ", "/reject ")):
                command, approval_id = text.split(maxsplit=1)
                decided = cast(
                    dict[str, object],
                    call(
                        "POST",
                        f"/approvals/{approval_id}/decision",
                        {"approved": command == "/approve"},
                    ),
                )
                print(f"{approval_id}: {decided.get('status')}", file=stdout)
            else:
                body: dict[str, object] = {"message": text}
                if conversation_id:
                    body["conversation_id"] = conversation_id
                reply = cast(dict[str, object], call("POST", "/copilot/chat", body))
                conversation_id = cast(str, reply["conversation_id"])
                _print_reply(reply, stdout)
        except RuntimeError as error:
            print(f"Error: {error}", file=stdout)
            if "conversation not found" in str(error):
                conversation_id = None


def _print_reply(reply: dict[str, object], out: TextIO) -> None:
    for update in cast(list[str], reply.get("approval_updates") or []):
        print(f"[update] {update}", file=out)
    print(f"[{reply['status']}] {reply['message']}", file=out)
    answer = cast(dict[str, object] | None, reply.get("answer"))
    citations = cast(list[dict[str, object]], answer.get("citations", [])) if answer else []
    for citation in citations:
        print(f"  source: {citation['title']} / {citation['section']}", file=out)
    for approval in cast(list[dict[str, object]], reply.get("pending_approvals") or []):
        roles = ", ".join(cast(list[str], approval["approver_roles"]))
        print(
            f"  waiting for {roles}: {approval['summary']} [{approval['approval_id']}]",
            file=out,
        )
    if reply.get("notice"):
        print(f"  note: {reply['notice']}", file=out)


def _print_approvals(approvals: Sequence[object], out: TextIO) -> None:
    if not approvals:
        print("Nothing waiting for your role.", file=out)
    for item in approvals:
        approval = cast(dict[str, object], item)
        print(f"- {approval['summary']} [{approval['approval_id']}]", file=out)


def _print_inbox(inbox: dict[str, object], out: TextIO) -> None:
    items = cast(list[dict[str, object]], inbox.get("items") or [])
    if not items:
        print("Nothing needs you right now.", file=out)
    for item in items:
        print(f"{item['priority']} {item['title']}", file=out)
        recommended = item.get("recommended")
        for option in cast(list[dict[str, object]], item.get("options") or []):
            marker = "*" if option["key"] == recommended else "-"
            print(f"   {marker} {option['label']}", file=out)
        if item.get("reason"):
            print(f"   why: {item['reason']}", file=out)


def chat_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chat with the Store Operations Copilot")
    parser.add_argument("--url", default=os.getenv("SMART_RETAIL_URL", "http://localhost:8000"))
    parser.add_argument("--api-key", default=os.getenv("SMART_RETAIL_API_KEY"))
    args = parser.parse_args(argv)
    return run_chat(_http_client(cast(str, args.url), cast(str | None, args.api_key)))


def format_findings(findings: Sequence[TriageFinding]) -> str:
    if not findings:
        return "No findings: every checked device, inventory signal and price looks normal."
    lines: list[str] = []
    for finding in findings:
        lines.append(f"{finding.priority.value} {finding.title}")
        lines.append(f"   {finding.detail}")
        for option in finding.options:
            marker = "*" if option.key == finding.recommended else "-"
            lines.append(f"   {marker} {option.label}")
        lines.append(f"   why: {finding.reason} ({finding.reference})")
    return "\n".join(lines)


def patrol_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Patrol stores and print prioritised findings")
    parser.add_argument("--store-id", default=None)
    parser.add_argument("--json", action="store_true", help="Print findings as JSON")
    parser.add_argument(
        "--fail-on-p0",
        action="store_true",
        help="Exit with status 2 when a P0 finding exists",
    )
    parser.add_argument(
        "--notify-url",
        default=os.getenv("SMART_RETAIL_PATROL_WEBHOOK_URL"),
        help="Chat webhook that receives new findings (default: SMART_RETAIL_PATROL_WEBHOOK_URL)",
    )
    parser.add_argument(
        "--notify-min-priority",
        choices=[priority.value for priority in Priority],
        default=os.getenv("SMART_RETAIL_PATROL_NOTIFY_PRIORITY", Priority.P0.value),
        help="Lowest priority that is sent to the webhook (default P0)",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=os.getenv("SMART_RETAIL_PATROL_STATE_FILE"),
        help="Remembers which findings were already sent, so each is sent once",
    )
    args = parser.parse_args(argv)
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        print("DATABASE_URL is required to patrol stores.", file=sys.stderr)
        return 1

    from smart_retail.repositories.postgres import (
        PostgresRetailRepository,
        build_session_factory,
    )

    repository = PostgresRetailRepository(build_session_factory(database_url))
    findings = triage_stores(repository, store_id=cast(str | None, args.store_id))
    return report_findings(
        findings,
        as_json=cast(bool, args.json),
        fail_on_p0=cast(bool, args.fail_on_p0),
        notifier=_notifier(args),
    )


def _notifier(args: argparse.Namespace) -> PatrolNotifier | None:
    url = cast(str | None, args.notify_url)
    if not url:
        return None
    state = cast(Path | str | None, args.state_file)
    return PatrolNotifier(
        url,
        minimum_priority=Priority(cast(str, args.notify_min_priority)),
        state_path=Path(state) if state else None,
    )


def report_findings(
    findings: Sequence[TriageFinding],
    *,
    as_json: bool = False,
    fail_on_p0: bool = False,
    notifier: PatrolNotifier | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Print findings, send new ones to the webhook, and return the exit status.

    Exit status: 2 when ``fail_on_p0`` and a P0 exists, 3 when the webhook failed, else 0.
    """

    out = stdout or sys.stdout
    err = stderr or sys.stderr
    if as_json:
        payload = to_jsonable_python([asdict(finding) for finding in findings])
        print(json.dumps(payload, indent=2), file=out)
    else:
        print(format_findings(findings), file=out)
    notify_failed = False
    if notifier is not None:
        try:
            sent = notifier.notify(findings)
        except NotificationError as error:
            print(f"Could not send the patrol notification: {error}", file=err)
            notify_failed = True
        else:
            if sent:
                print(f"Sent {len(sent)} new finding(s) to the webhook.", file=err)
    if fail_on_p0 and any(finding.priority is Priority.P0 for finding in findings):
        return 2
    return 3 if notify_failed else 0


if __name__ == "__main__":
    raise SystemExit(chat_main())
