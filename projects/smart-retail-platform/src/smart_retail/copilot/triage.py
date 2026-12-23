"""Rule-based store patrol that turns device signals into prioritised, decision-ready findings.

This is the proactive half of the Copilot. A coding agent such as Claude Code or Codex waits
for a developer to ask; a store-operations agent should notice a warm dairy case on its own.
The patrol runs without a language model, so it is cheap enough to schedule every few minutes
and its output is reproducible.

Rules come from the checked-in Refrigeration Unit Manual (v1):

* P0: verified readings above 5 °C for at least 15 minutes (section "High-temperature alarm").
* P1: a reading above 4 °C that still needs a second check (section "Normal temperature"),
  or a missing/impossible reading that may be a sensor fault (section "Sensor fault").
* P2: a device in maintenance or inactive, or a sensor that has gone quiet.

It also reads the latest analytics run, when there is one, and turns the newest inventory
anomaly for each store and SKU into a finding (Store Operations SOP v1):

* P1: a stockout (no units left of an item that usually sells), section "Stockout response".
* P2: low stock coverage or a demand spike.

It also checks prices that changed in the last 14 days. No manual sets limits for this, so the
thresholds are patrol defaults, and every fix is a price request that a pricing lead approves
(Store Operations SOP v1, section "Price change control"):

* P1: a currency the store does not normally use, or a price at least 5 times away from the
  store's own earlier price or from the median of the other stores (often a misplaced decimal).
* P2: a price more than double, or less than half, of either of those.

A price that stood for 14 days counts as accepted: it is no longer reported, and returning to
it is not an anomaly.

Every finding offers at least two options, names the recommended one and says why, so a
person can decide from the finding alone.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from hashlib import sha256
from itertools import groupby
from statistics import median

from smart_retail.analytics.anomalies import InventoryAnomalyResult
from smart_retail.domain import (
    Device,
    DeviceEventRecord,
    DeviceStatus,
    DeviceType,
    PriceHistory,
    PricePoint,
)
from smart_retail.repositories.base import RetailRepository

HIGH_TEMPERATURE_C = 5.0
VERIFY_TEMPERATURE_C = 4.0
SUSTAINED_HIGH = timedelta(minutes=15)
STALE_AFTER = timedelta(hours=2)
PLAUSIBLE_RANGE_C = (-40.0, 60.0)
MANUAL = "Refrigeration Unit Manual v1"
SOP = "Store Operations SOP v1"
MAX_ANOMALY_ROWS = 5_000

PRICE_REVIEW_WINDOW = timedelta(days=14)
"""How long a price stays under review. After that it counts as accepted."""
PRICE_GAP_FACTOR = 2
"""More than double or less than half is a gap; an ordinary half-price promotion is not."""
PRICE_SEVERE_FACTOR = 5
"""A gap this large is P1. Low enough to catch a decimal slip on top of a real change."""
PRICE_RETURN_TOLERANCE = Decimal("0.25")
"""A price this close to one the store used before counts as going back to it."""
MIN_COMPARISON_PRICES = 3
"""Fewer peer stores (or other prices at the store) than this say nothing about normal."""
PRICE_SKU_PAGE = 500
PRICE_POINTS = 10
MAX_PEER_EVIDENCE = 5
PRICE_REFERENCE = f"Patrol default threshold; corrections follow {SOP} / Price change control"

_TEMPERATURE_DEVICES = frozenset({DeviceType.TEMPERATURE_SENSOR, DeviceType.REFRIGERATION_UNIT})


class Priority(StrEnum):
    P0 = "P0"
    P1 = "P1"
    P2 = "P2"


@dataclass(frozen=True, slots=True)
class TriageOption:
    key: str
    label: str
    tradeoff: str


@dataclass(frozen=True, slots=True)
class TriageFinding:
    finding_id: str
    priority: Priority
    store_id: str
    device_id: str | None
    title: str
    detail: str
    evidence: tuple[str, ...]
    reference: str
    options: tuple[TriageOption, ...]
    recommended: str
    reason: str
    sku: str | None = None


def triage_stores(
    repository: RetailRepository,
    *,
    store_id: str | None = None,
    now: datetime | None = None,
    max_stores: int = 50,
    events_per_device: int = 20,
    include_inventory: bool = True,
    include_prices: bool = True,
) -> list[TriageFinding]:
    """Return findings for one store or all stores, most urgent first.

    With ``include_inventory``, anomalies from the latest analytics run are included too.
    With ``include_prices``, recently changed prices are checked against their own history and
    against the other stores, also when ``store_id`` limits the findings to one store.
    """

    checked_at = now or datetime.now(UTC)
    store_ids = (
        [store_id]
        if store_id is not None
        else [store.store_id for store in repository.find_stores(None, limit=max_stores)]
    )
    findings: list[TriageFinding] = []
    for current_store in store_ids:
        for device in repository.list_store_devices(current_store, limit=500):
            events = (
                repository.list_device_events(device.device_id, events_per_device)
                if device.device_type in _TEMPERATURE_DEVICES
                else []
            )
            findings.extend(assess_device(device, events, now=checked_at))
    if include_inventory:
        run = repository.latest_analytics_run()
        if run is not None:
            anomalies = repository.list_inventory_anomalies(
                run.run_id, store_id=store_id, sku=None, limit=MAX_ANOMALY_ROWS
            )
            findings.extend(assess_inventory(run.run_id, anomalies))
    if include_prices:
        findings.extend(_price_findings(repository, store_id=store_id, now=checked_at))
    order = {Priority.P0: 0, Priority.P1: 1, Priority.P2: 2}
    return sorted(
        findings,
        key=lambda item: (
            order[item.priority],
            item.store_id,
            item.device_id or "",
            item.sku or "",
        ),
    )


def assess_inventory(
    run_id: str,
    results: Sequence[InventoryAnomalyResult],
) -> list[TriageFinding]:
    """Turn the newest analytics result for each store and SKU into a finding.

    An anomaly on an older day that the newest day no longer shows is treated as resolved.
    """

    newest: dict[tuple[str, str], InventoryAnomalyResult] = {}
    for result in results:
        key = (result.store_id, result.sku)
        current = newest.get(key)
        if current is None or result.business_date > current.business_date:
            newest[key] = result
    findings: list[TriageFinding] = []
    for result in newest.values():
        if not result.is_anomaly:
            continue
        if "stockout" in result.reasons:
            findings.append(_stockout_finding(run_id, result))
        elif "low_stock_coverage" in result.reasons:
            findings.append(_low_coverage_finding(run_id, result))
        elif "demand_spike" in result.reasons:
            findings.append(_demand_spike_finding(run_id, result))
    return findings


def _price_findings(
    repository: RetailRepository, *, store_id: str | None, now: datetime
) -> list[TriageFinding]:
    findings: list[TriageFinding] = []
    currencies = repository.count_store_currencies(store_id)
    after_sku: str | None = None
    while True:
        histories = repository.list_recent_price_histories(
            changed_since=now - PRICE_REVIEW_WINDOW,
            store_id=store_id,
            after_sku=after_sku,
            sku_limit=PRICE_SKU_PAGE,
            points_per_price=PRICE_POINTS,
        )
        findings.extend(assess_prices(histories, currencies, now=now, store_id=store_id))
        if len({history.sku for history in histories}) < PRICE_SKU_PAGE:
            return findings
        after_sku = histories[-1].sku


def assess_prices(
    histories: Sequence[PriceHistory],
    store_currencies: Mapping[str, Mapping[str, int]],
    *,
    now: datetime,
    store_id: str | None = None,
) -> list[TriageFinding]:
    """Return at most one finding per store and SKU for prices still under review.

    ``histories`` must be grouped by SKU and hold every store that sells it. ``store_id``
    limits the findings, not the stores they are compared with.
    """

    findings: list[TriageFinding] = []
    for _, group in groupby(histories, key=lambda history: history.sku):
        reviews = [_review_price(history, now) for history in group]
        for review in reviews:
            if store_id is not None and review.history.store_id != store_id:
                continue
            if not review.under_review:
                continue
            peers = [other for other in reviews if other is not review]
            finding = _assess_price(
                review, peers, store_currencies.get(review.history.store_id, {})
            )
            if finding is not None:
                findings.append(finding)
    return findings


def assess_device(
    device: Device,
    events: Sequence[DeviceEventRecord],
    *,
    now: datetime,
) -> list[TriageFinding]:
    """Assess one device. ``events`` must be newest first, as the repository returns them."""

    findings: list[TriageFinding] = []
    if device.status is not DeviceStatus.ACTIVE:
        findings.append(_status_finding(device))
    if device.device_type not in _TEMPERATURE_DEVICES or device.status is not DeviceStatus.ACTIVE:
        return findings

    readings = [event for event in events if "temperature_c" in event.payload]
    if not readings:
        return findings
    latest = readings[0]
    latest_value = _temperature(latest)
    if latest_value is None:
        findings.append(_sensor_fault_finding(device, latest))
        return findings

    if latest_value > HIGH_TEMPERATURE_C:
        run: list[DeviceEventRecord] = []
        for event in readings:
            value = _temperature(event)
            if value is None or value <= HIGH_TEMPERATURE_C:
                break
            run.append(event)
        duration = run[0].observed_at - run[-1].observed_at
        if len(run) >= 2 and duration >= SUSTAINED_HIGH:
            findings.append(_sustained_high_finding(device, run, latest_value, duration))
        else:
            findings.append(_verify_finding(device, latest, latest_value, above_alarm=True))
    elif latest_value > VERIFY_TEMPERATURE_C:
        findings.append(_verify_finding(device, latest, latest_value, above_alarm=False))

    if now - latest.observed_at > STALE_AFTER:
        findings.append(_stale_finding(device, latest, now))
    return findings


def _temperature(event: DeviceEventRecord) -> float | None:
    value = event.payload.get("temperature_c")
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    reading = float(value)
    low, high = PLAUSIBLE_RANGE_C
    return reading if low <= reading <= high else None


def _finding_id(rule: str, device: Device, anchor: str) -> str:
    digest = sha256(f"{rule}\n{device.device_id}\n{anchor}".encode()).hexdigest()[:16]
    return f"finding-{digest}"


def _name(device: Device) -> str:
    return f"{device.display_name} ({device.device_id}) at {device.store_id}"


def _sustained_high_finding(
    device: Device,
    run: Sequence[DeviceEventRecord],
    latest_value: float,
    duration: timedelta,
) -> TriageFinding:
    minutes = int(duration.total_seconds() // 60)
    return TriageFinding(
        finding_id=_finding_id("sustained_high", device, run[-1].event_id),
        priority=Priority.P0,
        store_id=device.store_id,
        device_id=device.device_id,
        title=f"{_name(device)} has been above {HIGH_TEMPERATURE_C:g}°C for {minutes} minutes",
        detail=(
            f"Latest reading {latest_value:g}°C. {len(run)} consecutive readings above "
            f"{HIGH_TEMPERATURE_C:g}°C since {run[-1].observed_at.isoformat()}."
        ),
        evidence=tuple(event.event_id for event in run),
        reference=f"{MANUAL} / High-temperature alarm",
        options=(
            TriageOption(
                "open_work_order",
                "Move exposed product to a safe case, notify the store manager and open a "
                "critical refrigeration work order",
                "Costs a technician visit if the sensor turns out to be wrong.",
            ),
            TriageOption(
                "verify_first",
                "Check product temperature with a calibrated handheld thermometer first",
                "Saves a visit if the sensor is wrong, but product may keep warming meanwhile.",
            ),
            TriageOption("no_action", "Take no action", "Risks food safety; not advised."),
        ),
        recommended="open_work_order",
        reason=(
            "The manual says a reading above 5°C for 15 minutes needs product moved and a "
            "priority-one work order; the readings already cover that window."
        ),
    )


def _verify_finding(
    device: Device,
    latest: DeviceEventRecord,
    value: float,
    *,
    above_alarm: bool,
) -> TriageFinding:
    threshold = HIGH_TEMPERATURE_C if above_alarm else VERIFY_TEMPERATURE_C
    return TriageFinding(
        finding_id=_finding_id("verify_high", device, latest.event_id),
        priority=Priority.P1,
        store_id=device.store_id,
        device_id=device.device_id,
        title=f"{_name(device)} read {value:g}°C, above {threshold:g}°C",
        detail=(
            f"Reading at {latest.observed_at.isoformat()}. "
            + (
                "Not yet 15 minutes above 5°C, so this is not an alarm yet."
                if above_alarm
                else "Normal range is 1°C to 4°C."
            )
        ),
        evidence=(latest.event_id,),
        reference=f"{MANUAL} / Normal temperature",
        options=(
            TriageOption(
                "verify",
                "Verify against a second sensor or a calibrated handheld thermometer",
                "Takes a few minutes of store staff time.",
            ),
            TriageOption(
                "open_work_order",
                "Open a high-priority refrigeration work order now",
                "May send a technician for a single bad reading.",
            ),
            TriageOption(
                "wait",
                "Wait for the next reading",
                "Cheapest, but delays the response if the case is really warming.",
            ),
        ),
        recommended="verify",
        reason="The manual asks for a second reading before escalating a single high reading.",
    )


def _sensor_fault_finding(device: Device, latest: DeviceEventRecord) -> TriageFinding:
    return TriageFinding(
        finding_id=_finding_id("sensor_fault", device, latest.event_id),
        priority=Priority.P1,
        store_id=device.store_id,
        device_id=device.device_id,
        title=f"{_name(device)} sent a missing or impossible temperature",
        detail=f"Raw value: {latest.payload.get('temperature_c')!r}.",
        evidence=(latest.event_id,),
        reference=f"{MANUAL} / Sensor fault",
        options=(
            TriageOption(
                "inspect_sensor",
                "Inspect the sensor cable and compare with another sensor",
                "Needs someone at the case before deciding anything else.",
            ),
            TriageOption(
                "open_work_order",
                "Open a maintenance work order to replace the sensor",
                "Right if the sensor is damaged; wasted if the cable was loose.",
            ),
        ),
        recommended="inspect_sensor",
        reason="The manual says a bad reading may be a sensor fault rather than a cooling failure.",
    )


def _status_finding(device: Device) -> TriageFinding:
    return TriageFinding(
        finding_id=_finding_id("status", device, device.status.value),
        priority=Priority.P2,
        store_id=device.store_id,
        device_id=device.device_id,
        title=f"{_name(device)} is {device.status.value}",
        detail="Its readings are not being checked while it is not active.",
        evidence=(),
        reference="Device registry",
        options=(
            TriageOption("keep", "Leave it as it is", "Fine if the work is planned."),
            TriageOption(
                "confirm_with_store",
                "Confirm with the store when it will be back in service",
                "One message to the store manager.",
            ),
        ),
        recommended="confirm_with_store",
        reason="An unmonitored refrigeration device can hide a warm case.",
    )


def _stale_finding(device: Device, latest: DeviceEventRecord, now: datetime) -> TriageFinding:
    hours = round((now - latest.observed_at).total_seconds() / 3600, 1)
    return TriageFinding(
        finding_id=_finding_id("stale", device, latest.event_id),
        priority=Priority.P2,
        store_id=device.store_id,
        device_id=device.device_id,
        title=f"{_name(device)} has sent no reading for {hours:g} hours",
        detail=f"Last reading at {latest.observed_at.isoformat()}.",
        evidence=(latest.event_id,),
        reference=f"{MANUAL} / Sensor fault",
        options=(
            TriageOption(
                "check_connectivity",
                "Check the sensor's power and network connection",
                "A quick check by store staff.",
            ),
            TriageOption("ignore", "Ignore until the next patrol", "The case is unmonitored."),
        ),
        recommended="check_connectivity",
        reason="A silent sensor cannot raise a temperature alarm.",
    )


def _inventory_finding_id(rule: str, run_id: str, result: InventoryAnomalyResult) -> str:
    anchor = f"{rule}\n{run_id}\n{result.store_id}\n{result.sku}\n{result.business_date}"
    return f"finding-{sha256(anchor.encode()).hexdigest()[:16]}"


def _inventory_evidence(run_id: str, result: InventoryAnomalyResult) -> tuple[str, ...]:
    return (f"analytics run {run_id}", f"business date {result.business_date.isoformat()}")


def _demand_note(result: InventoryAnomalyResult) -> str:
    if result.trailing_demand is None:
        return ""
    return f" Recent demand is about {result.trailing_demand:g} units a day."


def _stockout_finding(run_id: str, result: InventoryAnomalyResult) -> TriageFinding:
    return TriageFinding(
        finding_id=_inventory_finding_id("stockout", run_id, result),
        priority=Priority.P1,
        store_id=result.store_id,
        device_id=None,
        sku=result.sku,
        title=f"{result.sku} is out of stock at {result.store_id}",
        detail=(
            f"Ending inventory was 0 on {result.business_date.isoformat()}."
            + _demand_note(result)
        ),
        evidence=_inventory_evidence(run_id, result),
        reference=f"{SOP} / Stockout response",
        options=(
            TriageOption(
                "check_backroom",
                "Check backroom inventory and open deliveries first",
                "Takes store staff a few minutes; may find units without ordering.",
            ),
            TriageOption(
                "replenishment_exception",
                "Add the item to the replenishment exception queue and confirm the next delivery",
                "Right if the backroom is empty; extra work if units were there.",
            ),
            TriageOption(
                "wait",
                "Wait for the next scheduled delivery",
                "Lost sales until it arrives.",
            ),
        ),
        recommended="check_backroom",
        reason=(
            "The SOP says to check backroom inventory and open deliveries before raising a "
            "replenishment exception, and never to change the price because of a stockout."
        ),
    )


def _low_coverage_finding(run_id: str, result: InventoryAnomalyResult) -> TriageFinding:
    return TriageFinding(
        finding_id=_inventory_finding_id("low_coverage", run_id, result),
        priority=Priority.P2,
        store_id=result.store_id,
        device_id=None,
        sku=result.sku,
        title=f"{result.sku} at {result.store_id} may run out before the next delivery",
        detail=(
            f"Stock on {result.business_date.isoformat()} covers less than the usual demand."
            + _demand_note(result)
        ),
        evidence=_inventory_evidence(run_id, result),
        reference=f"{SOP} / Stockout response",
        options=(
            TriageOption(
                "verify_delivery",
                "Verify the next delivery date and quantity",
                "One check with the replenishment team.",
            ),
            TriageOption(
                "replenishment_exception",
                "Raise a replenishment exception now",
                "Avoids a stockout but may over-order if a delivery is already close.",
            ),
            TriageOption("wait", "Wait and watch tomorrow's numbers", "Risks a stockout."),
        ),
        recommended="verify_delivery",
        reason="Knowing the next delivery decides whether an exception is needed at all.",
    )


def _demand_spike_finding(run_id: str, result: InventoryAnomalyResult) -> TriageFinding:
    return TriageFinding(
        finding_id=_inventory_finding_id("demand_spike", run_id, result),
        priority=Priority.P2,
        store_id=result.store_id,
        device_id=None,
        sku=result.sku,
        title=f"Sales of {result.sku} at {result.store_id} jumped well above normal",
        detail=(
            f"Unusually high sales on {result.business_date.isoformat()}." + _demand_note(result)
        ),
        evidence=_inventory_evidence(run_id, result),
        reference=f"{SOP} / Inventory discrepancy",
        options=(
            TriageOption(
                "recount",
                "Recount sellable units and check the receiving area",
                "A few minutes of staff time; catches a recording error or shrink.",
            ),
            TriageOption(
                "verify_delivery",
                "Verify the next delivery covers the higher demand",
                "Right if the demand is real, for example a local event.",
            ),
            TriageOption("wait", "Treat it as a one-off", "Fine if nothing else changes."),
        ),
        recommended="recount",
        reason=(
            "A sudden jump can be a recording error; the SOP asks for a recount before the "
            "system record is trusted or changed."
        ),
    )


@dataclass(frozen=True, slots=True)
class _PriceReview:
    history: PriceHistory
    current: PricePoint
    under_review: bool
    """Set inside the review window and not a return to a price that was accepted before."""
    jumped_from: PricePoint | None
    """The trusted earlier price that the current one is far away from, if any."""


@dataclass(frozen=True, slots=True)
class _PriceProblem:
    priority: Priority
    title: str
    detail: str
    evidence: tuple[str, ...]
    fix: TriageOption
    recommended: str
    reason: str


_CHECK_TICKET = TriageOption(
    "check_ticket",
    "Compare the price with its promotion or approved pricing ticket",
    "Takes a few minutes, during which the store keeps selling at this price.",
)
_KEEP_PRICE = TriageOption(
    "keep",
    "Keep the price because it is intended",
    "Nothing changes; customers are charged wrongly if it was a typing error.",
)


def _review_price(history: PriceHistory, now: datetime) -> _PriceReview:
    """Replay the history, oldest first, to find the price the current one is compared with.

    A price that jumped away is not trusted unless it then stood for the review window. So a
    typing error never becomes the baseline that makes its own correction look abrupt.
    """

    current = history.points[0]
    trusted: list[PricePoint] = []
    accepted_before = False
    for index in range(len(history.points) - 1, 0, -1):
        point = history.points[index]
        stood = history.points[index - 1].created_at - point.created_at
        if stood >= PRICE_REVIEW_WINDOW:
            accepted_before = accepted_before or _is_return(current, point)
            trusted.append(point)
        elif _jumped_from(point, trusted) is None:
            trusted.append(point)
    recent = current.created_at >= now - PRICE_REVIEW_WINDOW
    under_review = recent and not accepted_before
    return _PriceReview(
        history=history,
        current=current,
        under_review=under_review,
        jumped_from=_jumped_from(current, trusted) if under_review else None,
    )


def _jumped_from(point: PricePoint, trusted: Sequence[PricePoint]) -> PricePoint | None:
    comparable = [earlier for earlier in trusted if earlier.currency == point.currency]
    if not comparable or not _differs(point.amount, comparable[-1].amount, PRICE_GAP_FACTOR):
        return None
    if any(_is_return(point, earlier) for earlier in comparable):
        return None
    return comparable[-1]


def _is_return(point: PricePoint, earlier: PricePoint) -> bool:
    return point.currency == earlier.currency and (
        abs(point.amount - earlier.amount) <= earlier.amount * PRICE_RETURN_TOLERANCE
    )


def _differs(first: Decimal, second: Decimal, factor: int) -> bool:
    return max(first, second) > min(first, second) * factor


def _gap_priority(first: Decimal, second: Decimal) -> Priority:
    severe = max(first, second) >= min(first, second) * PRICE_SEVERE_FACTOR
    return Priority.P1 if severe else Priority.P2


def _assess_price(
    review: _PriceReview,
    peers: Sequence[_PriceReview],
    store_currencies: Mapping[str, int],
) -> TriageFinding | None:
    current = review.current
    # A peer that has itself just jumped says nothing about what is normal. Without this, a
    # wrong price sent to every store would vouch for itself and flag the first correction.
    comparable = [
        peer
        for peer in peers
        if peer.current.currency == current.currency and peer.jumped_from is None
    ]
    typical = (
        median(peer.current.amount for peer in comparable)
        if len(comparable) >= MIN_COMPARISON_PRICES
        else None
    )
    far_from_peers = typical is not None and _differs(current.amount, typical, PRICE_GAP_FACTOR)

    problems: list[_PriceProblem] = []
    expected = _expected_currency(current.currency, store_currencies, peers)
    if expected is not None:
        problems.append(_currency_problem(review, *expected))
    if review.jumped_from is not None and (typical is None or far_from_peers):
        problems.append(_jump_problem(review, review.jumped_from))
    if typical is not None and far_from_peers:
        problems.append(_peer_problem(review, comparable, typical))
    if not problems:
        return None
    problems.sort(key=lambda problem: problem.priority)  # Stable: keeps the order above.
    main, *others = problems
    anchor = f"price\n{review.history.store_id}\n{review.history.sku}\n{current.request_id}"
    return TriageFinding(
        # One ID per price change, whichever rule wins, so a change at another store cannot
        # make the notifier send the same problem again.
        finding_id=f"finding-{sha256(anchor.encode()).hexdigest()[:16]}",
        priority=main.priority,
        store_id=review.history.store_id,
        device_id=None,
        sku=review.history.sku,
        title=main.title,
        detail=" ".join(
            [
                main.detail,
                *(f"Also: {other.detail}" for other in others),
                f"Set at {current.created_at.isoformat()} with the reason "
                f'"{_shorten(current.reason)}".',
            ]
        ),
        evidence=tuple(
            dict.fromkeys(
                [current.request_id, *(item for problem in problems for item in problem.evidence)]
            )
        ),
        reference=PRICE_REFERENCE,
        options=(_CHECK_TICKET, main.fix, _KEEP_PRICE),
        recommended=main.recommended,
        reason=main.reason,
    )


def _expected_currency(
    currency: str,
    store_currencies: Mapping[str, int],
    peers: Sequence[_PriceReview],
) -> tuple[str, str] | None:
    """Return the currency that was expected and who uses it, or None when this one fits.

    The store's own prices decide first, so a store abroad is not flagged for its currency.
    """

    own = dict(store_currencies)
    own[currency] = max(0, own.get(currency, 0) - 1)
    usual = _majority(own)
    if usual is not None:
        return (usual, "most other prices at this store") if usual != currency else None
    if own[currency]:
        return None
    others: dict[str, int] = {}
    for peer in peers:
        others[peer.current.currency] = others.get(peer.current.currency, 0) + 1
    usual = _majority(others)
    if usual is None or usual == currency:
        return None
    return usual, "most other stores for this product"


def _majority(counts: Mapping[str, int]) -> str | None:
    total = sum(counts.values())
    if total < MIN_COMPARISON_PRICES:
        return None
    return next((name for name, count in counts.items() if count * 2 > total), None)


def _currency_problem(review: _PriceReview, expected: str, used_by: str) -> _PriceProblem:
    current = review.current
    return _PriceProblem(
        priority=Priority.P1,
        title=(
            f"{review.history.sku} at {review.history.store_id} is priced in "
            f"{current.currency}, not {expected}"
        ),
        detail=f"The price is {_money(current)}, but {used_by} are in {expected}.",
        evidence=(),
        fix=TriageOption(
            "request_correction",
            f"Request a price change in {expected}, which waits for a pricing lead",
            "Right if the currency was entered wrongly; the amount still needs confirming.",
        ),
        recommended="check_ticket",
        reason=(
            "The right amount cannot be worked out from a price in another currency, so the "
            "pricing ticket has to settle it."
        ),
    )


def _jump_problem(review: _PriceReview, before: PricePoint) -> _PriceProblem:
    current = review.current
    priority = _gap_priority(current.amount, before.amount)
    severe = priority is Priority.P1
    verb = "rose" if current.amount > before.amount else "fell"
    return _PriceProblem(
        priority=priority,
        title=(
            f"{review.history.sku} at {review.history.store_id} {verb} from {_money(before)} "
            f"to {_money(current)}"
        ),
        detail=(
            f"The price {verb} from {_money(before)} to {_money(current)}, a factor of "
            f"{_factor(current.amount, before.amount)}."
        ),
        evidence=(before.request_id,),
        fix=TriageOption(
            "request_correction",
            f"Request a price change back to {_money(before)}, which waits for a pricing lead",
            "Stops wrong sales soonest; needs undoing if the new price was intended.",
        ),
        recommended="request_correction" if severe else "check_ticket",
        reason=(
            "A gap this large is more often a misplaced decimal than a real price, and the "
            "pricing lead still checks the request before anything changes."
            if severe
            else "A promotion can explain a change of this size, and the SOP requires every "
            "price change to reference a promotion or an approved ticket."
        ),
    )


def _peer_problem(
    review: _PriceReview, peers: Sequence[_PriceReview], typical: Decimal
) -> _PriceProblem:
    current = review.current
    side = "above" if current.amount > typical else "below"
    usual = f"{typical:.2f} {current.currency}"
    return _PriceProblem(
        priority=_gap_priority(current.amount, typical),
        title=(
            f"{review.history.sku} at {review.history.store_id} costs {_money(current)}, far "
            f"{side} other stores"
        ),
        detail=(
            f"The price is {_money(current)}; the median of {len(peers)} other stores is "
            f"{usual}, a factor of {_factor(current.amount, typical)}."
        ),
        evidence=tuple(peer.current.request_id for peer in peers[:MAX_PEER_EVIDENCE]),
        fix=TriageOption(
            "request_correction",
            f"Request a price change towards {usual}, which waits for a pricing lead",
            "Right if this store has no reason for its own price; wrong for a local promotion.",
        ),
        recommended="check_ticket",
        reason=(
            "A store can have its own promotion, and the SOP requires every price change to "
            "reference a promotion or an approved ticket."
        ),
    )


def _money(point: PricePoint) -> str:
    return f"{point.amount:.2f} {point.currency}"


def _factor(first: Decimal, second: Decimal) -> str:
    return f"{max(first, second) / min(first, second):.1f}".removesuffix(".0")


def _shorten(text: str, limit: int = 120) -> str:
    return text if len(text) <= limit else f"{text[: limit - 3]}..."
