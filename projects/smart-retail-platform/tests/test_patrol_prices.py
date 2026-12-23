"""Tests for price findings in the store patrol."""

import io
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from smart_retail.api.app import create_app
from smart_retail.copilot import cli, triage
from smart_retail.copilot.notify import PatrolNotifier
from smart_retail.copilot.tools import ToolGateway, ToolInvocation
from smart_retail.copilot.triage import (
    PRICE_REVIEW_WINDOW,
    Priority,
    TriageFinding,
    assess_prices,
    triage_stores,
)
from smart_retail.domain import ActorRole, PriceChange, PriceHistory, PricePoint, Sku, Store
from smart_retail.knowledge.embedding import HashingEmbeddingProvider
from smart_retail.repositories import postgres
from smart_retail.repositories.memory import InMemoryRetailRepository
from smart_retail.security import ApiKeyAuthenticator, Principal

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
LONG_AGO = 60.0
USD_STORE = {"USD": 20}

Step = tuple[float, str] | tuple[float, str, str]
"""Days ago, amount and, when it is not USD, the currency."""


def _history(store_id: str, *steps: Step, sku: str = "milk-1") -> PriceHistory:
    """Build a history from steps given oldest first."""

    points = [
        PricePoint(
            request_id=f"{store_id}-{index}",
            amount=Decimal(step[1]),
            currency=step[2] if len(step) == 3 else "USD",
            reason="weekly promotion",
            created_at=NOW - timedelta(days=step[0]),
        )
        for index, step in enumerate(steps)
    ]
    return PriceHistory(store_id, sku, tuple(reversed(points)))


def _peers(*amounts: str, currency: str = "USD") -> list[PriceHistory]:
    return [
        _history(f"peer-{index}", (LONG_AGO, amount, currency))
        for index, amount in enumerate(amounts, start=1)
    ]


def _assess(
    *histories: PriceHistory, currencies: dict[str, int] = USD_STORE
) -> list[TriageFinding]:
    return assess_prices(histories, {"store-1": currencies}, now=NOW, store_id="store-1")


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("4.00", "8.00", None),
        ("4.00", "8.01", Priority.P2),
        ("4.00", "2.00", None),
        ("4.00", "1.99", Priority.P2),
        ("4.00", "19.99", Priority.P2),
        ("4.00", "20.00", Priority.P1),
        ("4.00", "0.80", Priority.P1),
        ("3.49", "34.90", Priority.P1),
        ("3.49", "0.35", Priority.P1),
    ],
)
def test_price_change_thresholds(before: str, after: str, expected: Priority | None) -> None:
    findings = _assess(_history("store-1", (LONG_AGO, before), (1, after)))

    assert [finding.priority for finding in findings] == ([expected] if expected else [])


def test_price_finding_can_be_decided_on_its_own() -> None:
    [finding] = _assess(_history("store-1", (LONG_AGO, "3.49"), (1, "34.90")))

    assert finding.title == "milk-1 at store-1 rose from 3.49 USD to 34.90 USD"
    assert "a factor of 10." in finding.detail
    assert '"weekly promotion"' in finding.detail
    assert (finding.sku, finding.device_id) == ("milk-1", None)
    assert finding.evidence == ("store-1-1", "store-1-0")
    assert finding.recommended == "request_correction"
    assert finding.recommended in {option.key for option in finding.options}
    assert len(finding.options) == 3
    assert "waits for a pricing lead" in finding.options[1].label
    assert finding.reference.startswith("Patrol default")


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param([(60, "3.49"), (2, "34.90"), (1, "3.49")], id="same price"),
        pytest.param([(60, "3.49"), (2, "34.90"), (1, "3.99")], id="close to the old price"),
        pytest.param([(60, "3.49"), (3, "34.90"), (2, "349.00"), (1, "3.49")], id="two errors"),
        pytest.param([(60, "3.49"), (30, "34.90"), (1, "3.49")], id="error stood for a month"),
        pytest.param([(2, "3.49"), (1.5, "34.90"), (1, "3.49")], id="new product"),
        pytest.param([(60, "3.49"), (2, "3.49", "CAD"), (1, "3.49")], id="wrong currency"),
    ],
)
def test_a_correction_is_not_an_anomaly(steps: Sequence[Step]) -> None:
    assert _assess(_history("store-1", *steps)) == []


def test_repeating_an_error_after_its_correction_is_reported_again() -> None:
    [finding] = _assess(
        _history("store-1", (60, "3.49"), (3, "34.90"), (2, "3.49"), (1, "34.90"))
    )

    assert finding.evidence[0] == "store-1-3"
    assert finding.priority is Priority.P1


def test_correcting_the_very_first_price_is_judged_by_the_other_stores() -> None:
    corrected = _history("store-1", (2, "34.90"), (1, "3.49"))

    assert _assess(corrected, *_peers("3.49", "3.59", "3.29")) == []
    # Without enough other stores nothing shows which of the two prices was wrong.
    assert len(_assess(corrected, *_peers("3.49", "3.59"))) == 1


def test_a_price_is_accepted_after_the_review_window() -> None:
    window = PRICE_REVIEW_WINDOW.days
    peers = _peers("3.49", "3.49", "3.49")

    assert _assess(_history("store-1", (LONG_AGO, "3.49"), (window, "34.90")), *peers)
    assert not _assess(_history("store-1", (LONG_AGO, "3.49"), (window + 0.01, "34.90")), *peers)
    # An airport store returns to its own long-standing price after a typing error.
    airport = _history("store-1", (LONG_AGO, "9.99"), (2, "99.90"), (1, "9.99"))
    assert not _assess(airport, *peers)


def test_peer_comparison_needs_three_stores_in_the_same_currency() -> None:
    new_price = _history("store-1", (1, "7.01"))

    assert _assess(new_price, *_peers("3.50", "3.50")) == []
    abroad = _history("peer-9", (LONG_AGO, "3.50", "EUR"))
    assert _assess(new_price, *_peers("3.50", "3.50"), abroad) == []
    # The median ignores one peer that is wrong itself.
    [finding] = _assess(new_price, *_peers("3.50", "3.50", "350.00"))
    assert finding.priority is Priority.P2
    assert finding.recommended == "check_ticket"
    assert finding.evidence == ("store-1-0", "peer-1-0", "peer-2-0", "peer-3-0")
    assert _assess(_history("store-1", (1, "7.00")), *_peers("3.50", "3.50", "3.50")) == []
    [severe] = _assess(_history("store-1", (1, "0.35")), *_peers("3.50", "3.50", "3.50"))
    assert severe.priority is Priority.P1


def test_an_error_sent_to_every_store_does_not_vouch_for_itself() -> None:
    stores = [f"store-{index}" for index in range(1, 6)]
    wrong = [_history(store, (LONG_AGO, "3.49"), (1, "34.90")) for store in stores]
    corrected = _history("store-1", (LONG_AGO, "3.49"), (1, "34.90"), (0.5, "3.49"))

    assert len(assess_prices(wrong, {}, now=NOW)) == 5
    after = assess_prices([corrected, *wrong[1:]], {}, now=NOW)
    assert [finding.store_id for finding in after] == stores[1:]


def test_unexpected_currency_uses_the_store_first_and_then_other_stores() -> None:
    wrong = _history("store-1", (1, "3.49", "CAD"))
    us_peers = _peers("3.49", "3.49", "3.49")

    [by_store] = _assess(wrong, currencies={"USD": 3, "CAD": 1})
    assert by_store.priority is Priority.P1
    assert "in CAD, not USD" in by_store.title
    assert _assess(wrong, currencies={"USD": 2, "CAD": 1}) == []
    [by_peers] = _assess(wrong, *us_peers, currencies={"CAD": 1})
    assert "most other stores" in by_peers.detail
    # A Canadian store among US stores is normal, and USD is the odd one out there.
    assert _assess(wrong, *us_peers, currencies={"CAD": 9}) == []
    assert _assess(wrong, *us_peers, currencies={"CAD": 2}) == []
    [default_usd] = _assess(_history("store-1", (1, "3.49")), currencies={"CAD": 9, "USD": 1})
    assert "in USD, not CAD" in default_usd.title


def test_one_finding_per_price_with_the_other_rules_in_the_detail() -> None:
    [finding] = _assess(
        _history("store-1", (LONG_AGO, "3.49"), (1, "34.90")), *_peers("3.49", "3.49", "3.49")
    )

    assert "rose from" in finding.title
    assert "Also: The price is 34.90 USD; the median of 3 other stores is 3.49" in finding.detail
    # A more urgent rule wins over an earlier one.
    [urgent] = _assess(
        _history("store-1", (LONG_AGO, "10.00"), (1, "25.00")), *_peers("3.49", "3.49", "3.49")
    )
    assert urgent.priority is Priority.P1
    assert "far above other stores" in urgent.title


def test_finding_id_follows_the_price_change_not_the_rule() -> None:
    price = _history("store-1", (LONG_AGO, "3.49"), (1, "34.90"))
    [alone] = _assess(price)
    [with_peers] = _assess(price, *_peers("3.49", "3.49", "3.49"))
    [changed_again] = _assess(_history("store-1", (60, "3.49"), (2, "34.90"), (1, "36.90")))

    assert alone.finding_id == with_peers.finding_id
    assert changed_again.finding_id != alone.finding_id


# --- through the repository, API, tool and CLI ------------------------------------------


def _set_price(
    repository: InMemoryRetailRepository, request_id: str, store_id: str, sku: str, amount: str
) -> None:
    repository.set_price(PriceChange(request_id, store_id, sku, Decimal(amount), "test"))


def _seeded_repository() -> InMemoryRetailRepository:
    repository = InMemoryRetailRepository()
    repository.create_sku(Sku("milk-1", "Whole Milk"))
    for index in range(1, 5):
        repository.create_store(Store(f"store-{index}", f"Store {index}"))
        _set_price(repository, f"seed-{index}", f"store-{index}", "milk-1", "3.49")
    return repository


def test_store_filter_still_compares_with_the_other_stores() -> None:
    repository = _seeded_repository()
    repository.create_store(Store("store-5", "New store"))
    _set_price(repository, "new-5", "store-5", "milk-1", "34.90")

    everywhere = triage_stores(repository)

    assert [finding.store_id for finding in everywhere] == ["store-5"]
    assert triage_stores(repository, store_id="store-5") == everywhere
    assert triage_stores(repository, store_id="store-1") == []
    assert triage_stores(repository, include_prices=False) == []


def test_every_page_of_products_is_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    repository = _seeded_repository()
    skus = [f"sku-{index}" for index in range(5)]
    for sku in skus:
        repository.create_sku(Sku(sku, sku))
        _set_price(repository, f"{sku}-a", "store-1", sku, "2.00")
        _set_price(repository, f"{sku}-b", "store-1", sku, "20.00")
    for size in (1, 2, 3, 6, 7):
        monkeypatch.setattr(triage, "PRICE_SKU_PAGE", size)
        assert [finding.sku for finding in triage_stores(repository)] == skus


def test_finding_is_sent_once_and_clears_when_the_price_is_corrected(tmp_path: Path) -> None:
    repository = _seeded_repository()
    _set_price(repository, "typo", "store-1", "milk-1", "34.90")
    posts: list[bytes] = []
    notifier = PatrolNotifier(
        "https://hooks.example.test/patrol",
        minimum_priority=Priority.P1,
        state_path=tmp_path / "state.json",
        post=lambda _url, body: posts.append(body),
    )

    first = triage_stores(repository)
    assert len(notifier.notify(first)) == 1
    # Sending the same price again, as a nightly sync does, is not a new problem.
    _set_price(repository, "nightly-sync", "store-1", "milk-1", "34.90")
    again = triage_stores(repository)
    assert [finding.finding_id for finding in again] == [first[0].finding_id]
    assert notifier.notify(again) == []
    _set_price(repository, "fix", "store-1", "milk-1", "3.49")
    assert triage_stores(repository) == []
    assert len(posts) == 1


def test_inbox_and_health_tool_show_price_findings_until_the_fix_is_approved() -> None:
    repository = _seeded_repository()
    _set_price(repository, "typo", "store-1", "milk-1", "34.90")
    client = TestClient(
        create_app(
            repository,
            embedding_provider=HashingEmbeddingProvider(),
            authenticator=ApiKeyAuthenticator(
                {"pricing-key": Principal("pricing-1", ActorRole.PRICING_LEAD)}
            ),
        )
    )
    gateway = ToolGateway(repository)

    def inbox() -> list[dict[str, object]]:
        response = client.get("/copilot/inbox", headers={"X-API-Key": "pricing-key"})
        assert response.status_code == 200
        return response.json()["items"]

    [item] = inbox()
    assert (item["kind"], item["priority"], item["sku"]) == ("finding", "P1", "milk-1")
    health = gateway.execute(ToolInvocation("c1", "review_store_health", {"store_id": None}))
    assert health.output is not None
    assert health.output["count"] == 1

    requested = gateway.execute(
        ToolInvocation(
            "c2",
            "set_price",
            {"store_id": "store-1", "sku": "milk-1", "new_price": "3.49", "reason": "typo"},
        )
    )
    assert [entry["kind"] for entry in inbox()] == ["finding", "approval"]
    decided = client.post(
        f"/approvals/{requested.approval_id}/decision",
        headers={"X-API-Key": "pricing-key"},
        json={"approved": True},
    )
    assert decided.status_code == 200
    assert inbox() == []


def test_patrol_command_prints_price_findings_without_failing_on_p0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = _seeded_repository()
    _set_price(repository, "typo", "store-1", "milk-1", "34.90")
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://unused")
    monkeypatch.delenv("SMART_RETAIL_PATROL_WEBHOOK_URL", raising=False)
    monkeypatch.setattr(postgres, "build_session_factory", lambda _url: None)
    monkeypatch.setattr(postgres, "PostgresRetailRepository", lambda _sessions: repository)
    output = io.StringIO()
    monkeypatch.setattr("sys.stdout", output)

    status = cli.patrol_main(["--fail-on-p0", "--store-id", "store-1"])

    assert status == 0
    assert output.getvalue().startswith("P1 milk-1 at store-1 rose from 3.49 USD to 34.90 USD")
    assert "* Request a price change back to 3.49 USD" in output.getvalue()
