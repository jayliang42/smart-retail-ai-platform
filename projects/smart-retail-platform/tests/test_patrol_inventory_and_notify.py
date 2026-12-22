"""Tests for inventory findings in the patrol, Chinese retrieval and patrol notifications."""

import io
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from smart_retail.analytics.anomalies import InventoryAnomalyResult
from smart_retail.analytics.results import AnalyticsRun
from smart_retail.copilot.cli import report_findings
from smart_retail.copilot.notify import NotificationError, PatrolNotifier, format_message
from smart_retail.copilot.triage import Priority, TriageFinding, TriageOption, triage_stores
from smart_retail.domain import ActorRole, Sku, Store
from smart_retail.knowledge.embedding import HashingEmbeddingProvider
from smart_retail.knowledge.glossary import contains_cjk, expand_query
from smart_retail.knowledge.ingestion import ingest_knowledge_manifest
from smart_retail.repositories.memory import InMemoryRetailRepository
from smart_retail.security import ApiKeyAuthenticator, Principal

KNOWLEDGE_MANIFEST = Path(__file__).parents[1] / "data" / "knowledge" / "manifest.json"
DAY = date(2026, 12, 21)


def _result(
    store_id: str,
    sku: str,
    business_date: date,
    *reasons: str,
) -> InventoryAnomalyResult:
    return InventoryAnomalyResult(
        store_id=store_id,
        sku=sku,
        business_date=business_date,
        is_anomaly=bool(reasons),
        reasons=reasons,
        trailing_demand=6.0,
    )


def _repository_with_run(*results: InventoryAnomalyResult) -> InMemoryRetailRepository:
    repository = InMemoryRetailRepository()
    repository.create_store(Store("store-1", "Chicago Loop"))
    repository.create_store(Store("store-2", "Evanston"))
    repository.create_sku(Sku("milk-1", "Whole Milk"))
    old = AnalyticsRun(
        "run-old", "v1", 1, "rules", "naive", created_at=datetime(2026, 1, 1, tzinfo=UTC)
    )
    repository.save_analytics_run(old, [_result("store-1", "milk-1", DAY, "stockout")], [])
    run = AnalyticsRun("run-new", "v1", len(results), "rules", "naive")
    repository.save_analytics_run(run, results, [])
    return repository


def test_latest_analytics_run_is_the_newest() -> None:
    repository = _repository_with_run()

    latest = repository.latest_analytics_run()

    assert latest is not None
    assert latest.run_id == "run-new"
    assert InMemoryRetailRepository().latest_analytics_run() is None


def test_patrol_reports_the_newest_inventory_anomaly_per_store_and_sku() -> None:
    repository = _repository_with_run(
        _result("store-1", "milk-1", DAY, "stockout"),
        _result("store-1", "milk-1", DAY - timedelta(days=1), "low_stock_coverage"),
        _result("store-2", "milk-1", DAY, "low_stock_coverage", "demand_spike"),
        # Resolved: the newest day for this pair is normal again.
        _result("store-2", "eggs-1", DAY),
        _result("store-2", "eggs-1", DAY - timedelta(days=1), "stockout"),
        _result("store-1", "bread-1", DAY, "demand_spike"),
    )

    findings = triage_stores(repository)

    summary = [(f.priority, f.store_id, f.sku, f.reference.split(" / ")[1]) for f in findings]
    assert summary == [
        (Priority.P1, "store-1", "milk-1", "Stockout response"),
        (Priority.P2, "store-1", "bread-1", "Inventory discrepancy"),
        (Priority.P2, "store-2", "milk-1", "Stockout response"),
    ]
    stockout = findings[0]
    assert stockout.device_id is None
    assert stockout.recommended == "check_backroom"
    assert "analytics run run-new" in stockout.evidence
    assert "6 units a day" in stockout.detail


def test_patrol_can_skip_inventory_and_filter_by_store() -> None:
    repository = _repository_with_run(
        _result("store-1", "milk-1", DAY, "stockout"),
        _result("store-2", "milk-1", DAY, "stockout"),
    )

    assert triage_stores(repository, include_inventory=False) == []
    assert [f.store_id for f in triage_stores(repository, store_id="store-2")] == ["store-2"]


def test_inbox_lists_inventory_findings_with_their_sku() -> None:
    from fastapi.testclient import TestClient

    from smart_retail.api.app import create_app

    repository = _repository_with_run(_result("store-1", "milk-1", DAY, "stockout"))
    authenticator = ApiKeyAuthenticator({"manager-key": Principal("m-1", ActorRole.MANAGER)})
    client = TestClient(create_app(repository, authenticator=authenticator))

    body = client.get("/copilot/inbox", headers={"X-API-Key": "manager-key"}).json()

    assert body["counts"] == {"P0": 0, "P1": 1, "P2": 0}
    item = body["items"][0]
    assert (item["sku"], item["device_id"]) == ("milk-1", None)
    assert item["recommended"] == "check_backroom"


def test_expand_query_adds_english_terms_only_for_chinese_text() -> None:
    english = "What should I do after a verified high-temperature alarm?"

    assert expand_query(english) == english
    assert not contains_cjk(english)
    expanded = expand_query("冷柜温度过高怎么办")
    assert expanded.startswith("冷柜温度过高怎么办 ")
    assert {"dairy", "case", "temperature", "high"} <= set(expanded.split())


@pytest.mark.parametrize(
    ("question", "section"),
    [
        ("冷柜温度过高超过 15 分钟，牛奶要怎么处理？", "High-temperature alarm"),
        ("牛奶缺货了，后仓也没有，怎么办？", "Stockout response"),
        ("降价超过百分之十要谁批准？", "Price change control"),
        ("温度传感器读数不对，是不是故障？", "Sensor fault"),
    ],
)
def test_chinese_questions_retrieve_the_english_procedure(question: str, section: str) -> None:
    repository = InMemoryRetailRepository()
    embedder = HashingEmbeddingProvider()
    ingest_knowledge_manifest(repository, embedder, KNOWLEDGE_MANIFEST)

    results = repository.search_knowledge(
        embedder.embed_texts([question])[0], source_ids=None, limit=3
    )

    assert section in [result.section for result in results]


def _finding(finding_id: str, priority: Priority) -> TriageFinding:
    return TriageFinding(
        finding_id=finding_id,
        priority=priority,
        store_id="store-1",
        device_id="sensor-1",
        title=f"{priority.value} finding {finding_id}",
        detail="detail",
        evidence=(),
        reference="Refrigeration Unit Manual v1 / High-temperature alarm",
        options=(TriageOption("act", "Act now", "cost"), TriageOption("wait", "Wait", "risk")),
        recommended="act",
        reason="reason",
    )


def test_notifier_sends_each_new_finding_once(tmp_path: Path) -> None:
    posts: list[dict[str, object]] = []
    notifier = PatrolNotifier(
        "https://hooks.example.test/patrol",
        state_path=tmp_path / "patrol-state.json",
        post=lambda _url, body: posts.append(json.loads(body)),
    )
    findings = [_finding("a", Priority.P0), _finding("b", Priority.P1)]

    first = notifier.notify(findings)
    second = notifier.notify(findings)
    third = notifier.notify([*findings, _finding("c", Priority.P0)])

    assert [f.finding_id for f in first] == ["a"]
    assert second == []
    assert [f.finding_id for f in third] == ["c"]
    assert len(posts) == 2
    text = str(posts[0]["text"])
    assert text.startswith("Store patrol: 1 P0 new")
    assert "Recommended: Act now" in text


def test_notifier_minimum_priority_and_url_check() -> None:
    posts: list[bytes] = []
    notifier = PatrolNotifier(
        "https://hooks.example.test/patrol",
        minimum_priority=Priority.P1,
        post=lambda _url, body: posts.append(body),
    )

    sent = notifier.notify([_finding("a", Priority.P1), _finding("b", Priority.P2)])

    assert [f.finding_id for f in sent] == ["a"]
    with pytest.raises(ValueError):
        PatrolNotifier("file:///etc/passwd")


def test_failed_notification_is_reported_and_retried_next_time(tmp_path: Path) -> None:
    state = tmp_path / "state.json"

    def failing(_url: str, _body: bytes) -> None:
        raise NotificationError("connection refused")

    stdout, stderr = io.StringIO(), io.StringIO()
    status = report_findings(
        [_finding("a", Priority.P0)],
        notifier=PatrolNotifier("https://hooks.example.test/x", state_path=state, post=failing),
        stdout=stdout,
        stderr=stderr,
    )

    assert status == 3
    assert "Could not send" in stderr.getvalue()
    assert not state.exists()
    assert (
        report_findings(
            [_finding("a", Priority.P0)],
            fail_on_p0=True,
            stdout=stdout,
            stderr=stderr,
        )
        == 2
    )


def test_notification_message_lists_at_most_ten_findings() -> None:
    message = format_message([_finding(str(index), Priority.P1) for index in range(12)])

    assert message.splitlines()[0] == "Store patrol: 12 P1 new"
    assert message.endswith("...and 2 more. Run smart-retail-patrol to see all.")
