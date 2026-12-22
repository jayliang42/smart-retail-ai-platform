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

Every finding offers at least two options, names the recommended one and says why, so a
person can decide from the finding alone.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from hashlib import sha256

from smart_retail.analytics.anomalies import InventoryAnomalyResult
from smart_retail.domain import Device, DeviceEventRecord, DeviceStatus, DeviceType
from smart_retail.repositories.base import RetailRepository

HIGH_TEMPERATURE_C = 5.0
VERIFY_TEMPERATURE_C = 4.0
SUSTAINED_HIGH = timedelta(minutes=15)
STALE_AFTER = timedelta(hours=2)
PLAUSIBLE_RANGE_C = (-40.0, 60.0)
MANUAL = "Refrigeration Unit Manual v1"
SOP = "Store Operations SOP v1"
MAX_ANOMALY_ROWS = 5_000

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
) -> list[TriageFinding]:
    """Return findings for one store or all stores, most urgent first.

    With ``include_inventory``, anomalies from the latest analytics run are included too.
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
