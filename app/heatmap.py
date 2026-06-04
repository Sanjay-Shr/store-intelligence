"""
Heatmap service for the Store Intelligence API.

Hackathon requirements implemented here for GET /stores/{store_id}/heatmap:
    - Returns zone visit frequency.
    - Returns average dwell per zone.
    - Produces normalized heatmap score from 0 to 100.
    - Flags LOW confidence when fewer than the configured minimum sessions exist.
    - Excludes staff from customer heatmap metrics.
    - Handles empty stores, all-staff clips, and zones with no dwell safely.

Business interpretation:
    The heatmap answers which store zones attract attention and how long
    visitors spend there. This supports questions like:
        - Which product zones get attention?
        - Which zones are dead spots?
        - Which zones have high traffic but low dwell?

Scoring alignment:
    The challenge explicitly asks for zone visit frequency, avg dwell, and a
    confidence flag when fewer than 20 sessions are present. The threshold is
    configurable through settings.heatmap_low_confidence_session_threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import and_, distinct, func, select
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import settings
from app.errors import DatabaseUnavailableError
from app.logging_config import get_logger
from app.models import EventRecord, EventType
from app.schemas import HeatmapZone, StoreHeatmapResponse, datetime_to_z

logger = get_logger(__name__)


ZONE_VISIT_EVENT_TYPES = (
    EventType.ZONE_ENTER.value,
    EventType.ZONE_DWELL.value,
    EventType.BILLING_QUEUE_JOIN.value,
    EventType.BILLING_QUEUE_ABANDON.value,
)

SESSION_EVENT_TYPES = (
    EventType.ENTRY.value,
    EventType.REENTRY.value,
    EventType.ZONE_ENTER.value,
    EventType.ZONE_DWELL.value,
    EventType.BILLING_QUEUE_JOIN.value,
    EventType.BILLING_QUEUE_ABANDON.value,
    EventType.EXIT.value,
)


@dataclass(slots=True)
class HeatmapWindow:
    """Optional heatmap time window."""

    start: datetime | None = None
    end: datetime | None = None

    def apply(self, conditions: list[Any]) -> list[Any]:
        if self.start is not None:
            conditions.append(EventRecord.timestamp >= self.start)
        if self.end is not None:
            conditions.append(EventRecord.timestamp <= self.end)
        return conditions


@dataclass(slots=True)
class ZoneAggregate:
    """Intermediate zone aggregate for heatmap scoring."""

    zone_id: str
    visit_count: int
    avg_dwell_ms: float
    dwell_event_count: int
    unique_visitors: int


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def normalize_datetime(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def normalize_window(start: datetime | None, end: datetime | None) -> HeatmapWindow:
    return HeatmapWindow(start=normalize_datetime(start), end=normalize_datetime(end))


def _customer_conditions(store_id: str, window: HeatmapWindow | None = None) -> list[Any]:
    conditions: list[Any] = [
        EventRecord.store_id == store_id,
        EventRecord.is_staff.is_(False),
    ]
    if window is not None:
        conditions = window.apply(conditions)
    return conditions


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def get_session_count(db: Session, store_id: str, window: HeatmapWindow | None = None) -> int:
    """
    Count non-staff sessions for confidence calculation.

    Uses session_id where available and visitor_id fallback otherwise. SQLite
    cannot easily COUNT DISTINCT COALESCE portably through all dialects with
    typing clarity, so this uses a lightweight distinct row query.
    """
    conditions = _customer_conditions(store_id, window)
    conditions.append(EventRecord.event_type.in_(SESSION_EVENT_TYPES))

    rows = db.execute(
        select(EventRecord.session_id, EventRecord.visitor_id)
        .where(and_(*conditions))
        .distinct()
    ).all()

    session_keys: set[str] = set()
    for session_id, visitor_id in rows:
        if session_id:
            session_keys.add(str(session_id))
        elif visitor_id:
            session_keys.add(f"{store_id}:{visitor_id}")
    return len(session_keys)


def get_zone_visit_counts(db: Session, store_id: str, window: HeatmapWindow | None = None) -> dict[str, tuple[int, int]]:
    """
    Return zone visit count and unique visitor count by zone.

    visit_count counts zone-level interaction events. unique_visitors captures
    breadth of engagement. Both are used in scoring to avoid a single visitor
    repeatedly inflating a zone too much.
    """
    conditions = _customer_conditions(store_id, window)
    conditions.extend(
        [
            EventRecord.zone_id.is_not(None),
            EventRecord.event_type.in_(ZONE_VISIT_EVENT_TYPES),
        ]
    )

    rows = db.execute(
        select(
            EventRecord.zone_id,
            func.count(EventRecord.id).label("visit_count"),
            func.count(distinct(EventRecord.visitor_id)).label("unique_visitors"),
        )
        .where(and_(*conditions))
        .group_by(EventRecord.zone_id)
        .order_by(EventRecord.zone_id)
    ).all()

    return {
        str(zone_id): (_safe_int(visit_count), _safe_int(unique_visitors))
        for zone_id, visit_count, unique_visitors in rows
        if zone_id
    }


def get_zone_dwell_averages(db: Session, store_id: str, window: HeatmapWindow | None = None) -> dict[str, tuple[float, int]]:
    """Return average dwell and dwell event count by zone."""
    conditions = _customer_conditions(store_id, window)
    conditions.extend(
        [
            EventRecord.event_type == EventType.ZONE_DWELL.value,
            EventRecord.zone_id.is_not(None),
            EventRecord.dwell_ms.is_not(None),
        ]
    )

    rows = db.execute(
        select(
            EventRecord.zone_id,
            func.avg(EventRecord.dwell_ms).label("avg_dwell_ms"),
            func.count(EventRecord.id).label("dwell_event_count"),
        )
        .where(and_(*conditions))
        .group_by(EventRecord.zone_id)
        .order_by(EventRecord.zone_id)
    ).all()

    return {
        str(zone_id): (round(_safe_float(avg_dwell_ms), 2), _safe_int(dwell_event_count))
        for zone_id, avg_dwell_ms, dwell_event_count in rows
        if zone_id
    }


def build_zone_aggregates(db: Session, store_id: str, window: HeatmapWindow | None = None) -> list[ZoneAggregate]:
    """Build merged zone aggregates from visit and dwell data."""
    visits = get_zone_visit_counts(db, store_id, window)
    dwell = get_zone_dwell_averages(db, store_id, window)
    zone_ids = sorted(set(visits.keys()) | set(dwell.keys()))

    aggregates: list[ZoneAggregate] = []
    for zone_id in zone_ids:
        visit_count, unique_visitors = visits.get(zone_id, (0, 0))
        avg_dwell_ms, dwell_event_count = dwell.get(zone_id, (0.0, 0))
        aggregates.append(
            ZoneAggregate(
                zone_id=zone_id,
                visit_count=visit_count,
                avg_dwell_ms=avg_dwell_ms,
                dwell_event_count=dwell_event_count,
                unique_visitors=unique_visitors,
            )
        )
    return aggregates


def compute_normalized_scores(aggregates: list[ZoneAggregate]) -> dict[str, float]:
    """
    Compute normalized heatmap score 0-100.

    Score combines:
        - visit_count intensity
        - average dwell intensity
        - unique visitor breadth

    Formula uses max-normalization per store/window to remain robust across
    Store 1 vs Store 2 and small demo clips.
    """
    if not aggregates:
        return {}

    max_visits = max((agg.visit_count for agg in aggregates), default=0)
    max_dwell = max((agg.avg_dwell_ms for agg in aggregates), default=0.0)
    max_unique_visitors = max((agg.unique_visitors for agg in aggregates), default=0)

    scores: dict[str, float] = {}
    for agg in aggregates:
        visit_component = (agg.visit_count / max_visits) if max_visits > 0 else 0.0
        dwell_component = (agg.avg_dwell_ms / max_dwell) if max_dwell > 0 else 0.0
        breadth_component = (agg.unique_visitors / max_unique_visitors) if max_unique_visitors > 0 else 0.0

        # Visit frequency is the primary heatmap signal; dwell and breadth add
        # business context without overpowering footfall.
        raw_score = (0.55 * visit_component) + (0.30 * dwell_component) + (0.15 * breadth_component)
        normalized = round(max(0.0, min(float(settings.heatmap_normalized_max_score), raw_score * 100.0)), 2)
        scores[agg.zone_id] = normalized

    return scores


def confidence_for_zone(session_count: int) -> tuple[str, str | None]:
    """Return confidence label and reason based on session threshold."""
    threshold = settings.heatmap_low_confidence_session_threshold
    if session_count < threshold:
        return (
            "LOW",
            f"Only {session_count} non-staff sessions found; confidence threshold is {threshold} sessions.",
        )
    return "HIGH", None


# -----------------------------------------------------------------------------
# Public service
# -----------------------------------------------------------------------------

def get_store_heatmap(
    *,
    db: Session,
    store_id: str,
    start: datetime | None = None,
    end: datetime | None = None,
) -> StoreHeatmapResponse:
    """Compute heatmap response for a store."""
    window = normalize_window(start, end)

    try:
        session_count = get_session_count(db, store_id, window)
        aggregates = build_zone_aggregates(db, store_id, window)
        scores = compute_normalized_scores(aggregates)
        confidence, confidence_reason = confidence_for_zone(session_count)
        low_confidence = confidence == "LOW"

        zones = [
            HeatmapZone(
                zone_id=agg.zone_id,
                visit_count=agg.visit_count,
                avg_dwell_ms=round(agg.avg_dwell_ms, 2),
                normalized_score=scores.get(agg.zone_id, 0.0),
                confidence=confidence,  # type: ignore[arg-type]
                confidence_reason=confidence_reason,
            )
            for agg in sorted(aggregates, key=lambda item: (-scores.get(item.zone_id, 0.0), item.zone_id))
        ]

        response = StoreHeatmapResponse(
            store_id=store_id,
            zones=zones,
            session_count=session_count,
            low_confidence=low_confidence,
            generated_at=datetime_to_z(utc_now()) or "",
        )

        logger.info(
            "store_heatmap_computed",
            extra={
                "store_id": store_id,
                "zone_count": len(zones),
                "session_count": session_count,
                "low_confidence": low_confidence,
            },
        )
        return response

    except OperationalError as exc:
        logger.exception("heatmap_database_operational_error", extra={"store_id": store_id})
        raise DatabaseUnavailableError(original_error=exc) from exc
    except SQLAlchemyError as exc:
        logger.exception("heatmap_database_error", extra={"store_id": store_id})
        raise DatabaseUnavailableError("Failed to compute store heatmap.", original_error=exc) from exc


def get_heatmap_debug_breakdown(
    *,
    db: Session,
    store_id: str,
    start: datetime | None = None,
    end: datetime | None = None,
) -> dict[str, Any]:
    """Return debug details for tests and validation scripts."""
    window = normalize_window(start, end)
    session_count = get_session_count(db, store_id, window)
    aggregates = build_zone_aggregates(db, store_id, window)
    scores = compute_normalized_scores(aggregates)

    return {
        "store_id": store_id,
        "session_count": session_count,
        "low_confidence_threshold": settings.heatmap_low_confidence_session_threshold,
        "zones": [
            {
                "zone_id": agg.zone_id,
                "visit_count": agg.visit_count,
                "avg_dwell_ms": agg.avg_dwell_ms,
                "dwell_event_count": agg.dwell_event_count,
                "unique_visitors": agg.unique_visitors,
                "normalized_score": scores.get(agg.zone_id, 0.0),
            }
            for agg in aggregates
        ],
    }
