"""
Anomaly detection service for the Store Intelligence API.

Hackathon requirements implemented here for GET /stores/{store_id}/anomalies:
    - Detects billing queue spikes.
    - Detects conversion drops.
    - Detects zone dead spots.
    - Returns severity: INFO / WARN / CRITICAL.
    - Returns triggering_event_ids for every anomaly whenever relevant events exist.
    - Excludes staff from customer-facing anomaly signals.
    - Handles empty stores, all-staff clips, zero purchases, and low-volume data safely.

Design principles:
    - Keep anomaly logic deterministic and explainable for hackathon review.
    - Avoid hidden ML thresholds that cannot be defended.
    - Prefer explicit thresholds from app.config.
    - Return no anomaly rather than fabricate certainty when supporting evidence is absent.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import and_, desc, distinct, func, select
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import settings
from app.errors import DatabaseUnavailableError
from app.logging_config import get_logger, log_anomaly_detected
from app.metrics import (
    calculate_conversion_rate,
    get_converted_visitors,
    get_unique_visitors,
    normalize_datetime,
)
from app.models import AnomalySeverity, EventRecord, EventType
from app.schemas import AnomalyType, StoreAnomaliesResponse, StoreAnomaly, datetime_to_z

logger = get_logger(__name__)


BILLING_ZONE_HINTS = ("BILL", "CHECKOUT", "COUNTER", "POS", "QUEUE", "CASH")
ZONE_VISIT_EVENT_TYPES = (
    EventType.ZONE_ENTER.value,
    EventType.ZONE_DWELL.value,
    EventType.BILLING_QUEUE_JOIN.value,
    EventType.BILLING_QUEUE_ABANDON.value,
)


@dataclass(slots=True)
class AnomalyWindow:
    """Optional anomaly time window."""

    start: datetime | None = None
    end: datetime | None = None

    def apply(self, conditions: list[Any]) -> list[Any]:
        if self.start is not None:
            conditions.append(EventRecord.timestamp >= self.start)
        if self.end is not None:
            conditions.append(EventRecord.timestamp <= self.end)
        return conditions


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def normalize_window(start: datetime | None, end: datetime | None) -> AnomalyWindow:
    return AnomalyWindow(start=normalize_datetime(start), end=normalize_datetime(end))


def _customer_conditions(store_id: str, window: AnomalyWindow | None = None) -> list[Any]:
    conditions: list[Any] = [
        EventRecord.store_id == store_id,
        EventRecord.is_staff.is_(False),
    ]
    if window is not None:
        conditions = window.apply(conditions)
    return conditions


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _severity_for_queue_depth(queue_depth: int) -> str:
    if queue_depth >= settings.queue_spike_critical_threshold:
        return AnomalySeverity.CRITICAL.value
    if queue_depth >= settings.queue_spike_warn_threshold:
        return AnomalySeverity.WARN.value
    return AnomalySeverity.INFO.value


def _severity_for_conversion_rate(conversion_rate: float) -> str:
    if conversion_rate <= settings.conversion_drop_critical_rate:
        return AnomalySeverity.CRITICAL.value
    if conversion_rate <= settings.conversion_drop_warn_rate:
        return AnomalySeverity.WARN.value
    return AnomalySeverity.INFO.value


def zone_looks_like_billing(zone_id: str | None) -> bool:
    if not zone_id:
        return False
    upper = zone_id.upper()
    return any(hint in upper for hint in BILLING_ZONE_HINTS)


def detect_queue_spike(db: Session, store_id: str, window: AnomalyWindow | None = None) -> StoreAnomaly | None:
    """
    Detect current billing queue spike from latest queue_depth signal.

    Trigger condition:
        latest queue_depth >= settings.queue_spike_depth_threshold
    """
    conditions = _customer_conditions(store_id, window)
    conditions.append(EventRecord.queue_depth.is_not(None))

    latest_event = db.execute(
        select(EventRecord)
        .where(and_(*conditions))
        .order_by(desc(EventRecord.timestamp), desc(EventRecord.id))
        .limit(1)
    ).scalar_one_or_none()

    if latest_event is None:
        return None

    queue_depth = max(0, _safe_int(latest_event.queue_depth, 0))
    if queue_depth < settings.queue_spike_depth_threshold:
        return None

    severity = _severity_for_queue_depth(queue_depth)
    anomaly = StoreAnomaly(
        type=AnomalyType.BILLING_QUEUE_SPIKE,
        severity=severity,
        message=(
            f"Billing queue depth is {queue_depth}, which meets or exceeds "
            f"the configured threshold of {settings.queue_spike_depth_threshold}."
        ),
        triggering_event_ids=[latest_event.event_id],
        metric_value=float(queue_depth),
        threshold_value=float(settings.queue_spike_depth_threshold),
        detected_at=datetime_to_z(utc_now()) or "",
    )
    log_anomaly_detected(
        store_id=store_id,
        anomaly_type=str(anomaly.type),
        severity=str(anomaly.severity),
        triggering_event_ids=anomaly.triggering_event_ids,
        message=anomaly.message,
    )
    return anomaly


def _sample_conversion_triggering_events(db: Session, store_id: str, window: AnomalyWindow | None = None) -> list[str]:
    """Return recent event IDs supporting conversion-drop context."""
    conditions = _customer_conditions(store_id, window)
    conditions.append(
        EventRecord.event_type.in_(
            [
                EventType.ENTRY.value,
                EventType.REENTRY.value,
                EventType.BILLING_QUEUE_JOIN.value,
                EventType.BILLING_QUEUE_ABANDON.value,
                EventType.EXIT.value,
            ]
        )
    )
    rows = db.execute(
        select(EventRecord.event_id)
        .where(and_(*conditions))
        .order_by(desc(EventRecord.timestamp), desc(EventRecord.id))
        .limit(10)
    ).scalars().all()
    return [str(row) for row in rows]


def detect_conversion_drop(db: Session, store_id: str, window: AnomalyWindow | None = None) -> StoreAnomaly | None:
    """
    Detect conversion drop using current conversion rate thresholds.

    Trigger condition:
        unique_visitors > 0 and conversion_rate <= configured warn threshold.

    No anomaly is emitted for zero visitors because there is no denominator.
    """
    unique_visitors = get_unique_visitors(db, store_id, window)  # type: ignore[arg-type]
    if unique_visitors <= 0:
        return None

    converted_visitors = get_converted_visitors(db, store_id, window)  # type: ignore[arg-type]
    conversion_rate = calculate_conversion_rate(unique_visitors, converted_visitors)

    if conversion_rate > settings.conversion_drop_warn_rate:
        return None

    severity = _severity_for_conversion_rate(conversion_rate)
    triggering_event_ids = _sample_conversion_triggering_events(db, store_id, window)

    anomaly = StoreAnomaly(
        type=AnomalyType.CONVERSION_DROP,
        severity=severity,
        message=(
            f"Conversion rate is {conversion_rate:.2%} with {converted_visitors} converted "
            f"visitor(s) out of {unique_visitors} unique non-staff visitor(s). "
            f"Configured warning threshold is {settings.conversion_drop_warn_rate:.2%}."
        ),
        triggering_event_ids=triggering_event_ids,
        metric_value=float(conversion_rate),
        threshold_value=float(settings.conversion_drop_warn_rate),
        detected_at=datetime_to_z(utc_now()) or "",
    )
    log_anomaly_detected(
        store_id=store_id,
        anomaly_type=str(anomaly.type),
        severity=str(anomaly.severity),
        triggering_event_ids=anomaly.triggering_event_ids,
        message=anomaly.message,
    )
    return anomaly


def _zone_visit_and_dwell_rows(db: Session, store_id: str, window: AnomalyWindow | None = None) -> list[tuple[str, int, float, list[str]]]:
    """
    Return zone-level visits, average dwell and sample triggering events.

    The function uses separate queries to keep SQLite compatibility simple.
    """
    conditions = _customer_conditions(store_id, window)
    conditions.extend(
        [
            EventRecord.zone_id.is_not(None),
            EventRecord.event_type.in_(ZONE_VISIT_EVENT_TYPES),
        ]
    )

    zone_rows = db.execute(
        select(
            EventRecord.zone_id,
            func.count(EventRecord.id).label("visit_count"),
            func.avg(EventRecord.dwell_ms).label("avg_dwell_ms"),
        )
        .where(and_(*conditions))
        .group_by(EventRecord.zone_id)
    ).all()

    results: list[tuple[str, int, float, list[str]]] = []
    for zone_id, visit_count, avg_dwell_ms in zone_rows:
        if not zone_id:
            continue
        event_id_rows = db.execute(
            select(EventRecord.event_id)
            .where(and_(*_customer_conditions(store_id, window), EventRecord.zone_id == zone_id))
            .order_by(desc(EventRecord.timestamp), desc(EventRecord.id))
            .limit(5)
        ).scalars().all()
        results.append(
            (
                str(zone_id),
                _safe_int(visit_count),
                _safe_float(avg_dwell_ms),
                [str(event_id) for event_id in event_id_rows],
            )
        )
    return results


def detect_zone_dead_spots(db: Session, store_id: str, window: AnomalyWindow | None = None) -> list[StoreAnomaly]:
    """
    Detect low-engagement zones.

    Trigger condition:
        zone visit_count <= settings.zone_dead_spot_min_visits OR
        average dwell <= settings.zone_dead_spot_min_dwell_ms

    Billing zones are excluded from dead-spot checks because low dwell at checkout
    can be operationally positive rather than problematic.
    """
    anomalies: list[StoreAnomaly] = []
    rows = _zone_visit_and_dwell_rows(db, store_id, window)

    for zone_id, visit_count, avg_dwell_ms, event_ids in rows:
        if zone_looks_like_billing(zone_id):
            continue

        low_visits = visit_count <= settings.zone_dead_spot_min_visits
        low_dwell = avg_dwell_ms <= settings.zone_dead_spot_min_dwell_ms
        if not (low_visits or low_dwell):
            continue

        reasons: list[str] = []
        if low_visits:
            reasons.append(
                f"visit count {visit_count} is at or below threshold {settings.zone_dead_spot_min_visits}"
            )
        if low_dwell:
            reasons.append(
                f"average dwell {avg_dwell_ms:.0f} ms is at or below threshold {settings.zone_dead_spot_min_dwell_ms} ms"
            )

        severity = AnomalySeverity.WARN.value if low_visits and low_dwell else AnomalySeverity.INFO.value
        anomaly = StoreAnomaly(
            type=AnomalyType.ZONE_DEAD_SPOT,
            severity=severity,
            message=f"Zone '{zone_id}' may be a dead spot: " + "; ".join(reasons) + ".",
            triggering_event_ids=event_ids,
            metric_value=float(visit_count),
            threshold_value=float(settings.zone_dead_spot_min_visits),
            detected_at=datetime_to_z(utc_now()) or "",
        )
        anomalies.append(anomaly)
        log_anomaly_detected(
            store_id=store_id,
            anomaly_type=str(anomaly.type),
            severity=str(anomaly.severity),
            triggering_event_ids=anomaly.triggering_event_ids,
            message=anomaly.message,
        )

    return anomalies


def get_non_staff_event_count(db: Session, store_id: str, window: AnomalyWindow | None = None) -> int:
    """Return non-staff event count for gating low-evidence anomalies."""
    conditions = _customer_conditions(store_id, window)
    count = db.execute(select(func.count(EventRecord.id)).where(and_(*conditions))).scalar_one()
    return int(count or 0)


def get_distinct_zone_count(db: Session, store_id: str, window: AnomalyWindow | None = None) -> int:
    """Return distinct non-staff zones observed."""
    conditions = _customer_conditions(store_id, window)
    conditions.append(EventRecord.zone_id.is_not(None))
    count = db.execute(select(func.count(distinct(EventRecord.zone_id))).where(and_(*conditions))).scalar_one()
    return int(count or 0)


# -----------------------------------------------------------------------------
# Public service
# -----------------------------------------------------------------------------

def get_store_anomalies(
    *,
    db: Session,
    store_id: str,
    start: datetime | None = None,
    end: datetime | None = None,
) -> StoreAnomaliesResponse:
    """Compute active anomalies for a store."""
    window = normalize_window(start, end)

    try:
        anomalies: list[StoreAnomaly] = []

        queue_spike = detect_queue_spike(db, store_id, window)
        if queue_spike is not None:
            anomalies.append(queue_spike)

        conversion_drop = detect_conversion_drop(db, store_id, window)
        if conversion_drop is not None:
            anomalies.append(conversion_drop)

        # Only evaluate zone dead spots when there is some zone evidence.
        if get_non_staff_event_count(db, store_id, window) > 0 and get_distinct_zone_count(db, store_id, window) > 0:
            anomalies.extend(detect_zone_dead_spots(db, store_id, window))

        response = StoreAnomaliesResponse(
            store_id=store_id,
            anomalies=anomalies,
            active_count=len(anomalies),
            generated_at=datetime_to_z(utc_now()) or "",
        )

        logger.info(
            "store_anomalies_computed",
            extra={
                "store_id": store_id,
                "active_count": response.active_count,
                "anomaly_types": [str(anomaly.type) for anomaly in anomalies],
            },
        )
        return response

    except OperationalError as exc:
        logger.exception("anomalies_database_operational_error", extra={"store_id": store_id})
        raise DatabaseUnavailableError(original_error=exc) from exc
    except SQLAlchemyError as exc:
        logger.exception("anomalies_database_error", extra={"store_id": store_id})
        raise DatabaseUnavailableError("Failed to compute store anomalies.", original_error=exc) from exc


def get_anomaly_debug_breakdown(
    *,
    db: Session,
    store_id: str,
    start: datetime | None = None,
    end: datetime | None = None,
) -> dict[str, Any]:
    """Return debug values used by anomaly rules."""
    window = normalize_window(start, end)
    unique_visitors = get_unique_visitors(db, store_id, window)  # type: ignore[arg-type]
    converted_visitors = get_converted_visitors(db, store_id, window)  # type: ignore[arg-type]
    conversion_rate = calculate_conversion_rate(unique_visitors, converted_visitors)

    latest_queue_event = db.execute(
        select(EventRecord)
        .where(and_(*_customer_conditions(store_id, window), EventRecord.queue_depth.is_not(None)))
        .order_by(desc(EventRecord.timestamp), desc(EventRecord.id))
        .limit(1)
    ).scalar_one_or_none()

    return {
        "store_id": store_id,
        "unique_visitors": unique_visitors,
        "converted_visitors": converted_visitors,
        "conversion_rate": conversion_rate,
        "conversion_warn_threshold": settings.conversion_drop_warn_rate,
        "conversion_critical_threshold": settings.conversion_drop_critical_rate,
        "latest_queue_depth": latest_queue_event.queue_depth if latest_queue_event else None,
        "queue_spike_threshold": settings.queue_spike_depth_threshold,
        "queue_warn_threshold": settings.queue_spike_warn_threshold,
        "queue_critical_threshold": settings.queue_spike_critical_threshold,
        "zone_dead_spot_min_visits": settings.zone_dead_spot_min_visits,
        "zone_dead_spot_min_dwell_ms": settings.zone_dead_spot_min_dwell_ms,
        "non_staff_event_count": get_non_staff_event_count(db, store_id, window),
        "distinct_zone_count": get_distinct_zone_count(db, store_id, window),
        "zone_rows": [
            {
                "zone_id": zone_id,
                "visit_count": visit_count,
                "avg_dwell_ms": avg_dwell_ms,
                "event_ids": event_ids,
            }
            for zone_id, visit_count, avg_dwell_ms, event_ids in _zone_visit_and_dwell_rows(db, store_id, window)
        ],
    }
