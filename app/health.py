"""
Health service for the Store Intelligence API.

Hackathon requirements implemented here for GET /health:
    - Returns service status.
    - Returns database connectivity status.
    - Returns last event timestamp per store.
    - Returns stale feed warning if no event has arrived for more than the
      configured threshold, default 10 minutes.
    - Handles stores with no events.
    - Does not crash when database is unavailable; returns unavailable/degraded
      information that can be converted to a structured API response.

Operational interpretation:
    This endpoint is what an on-call engineer checks first. It must be simple,
    stable, and truthful. It should not hide stale or missing data feeds.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import desc, func, select
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import settings
from app.database import check_database_health
from app.errors import DatabaseUnavailableError
from app.logging_config import get_logger, log_health_status
from app.models import EventRecord, StoreHealthSnapshot
from app.schemas import HealthResponse, StoreFeedHealth, datetime_to_z

logger = get_logger(__name__)


@dataclass(slots=True)
class StoreLastEvent:
    """Internal representation of latest event metadata for a store."""

    store_id: str
    last_event_timestamp: datetime | None
    last_event_id: str | None = None
    total_events_seen: int = 0


def utc_now() -> datetime:
    """Return timezone-aware current UTC datetime."""
    return datetime.now(timezone.utc)


def normalize_datetime(value: datetime | None) -> datetime | None:
    """Normalize optional datetime to timezone-aware UTC."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def minutes_since(value: datetime | None, now: datetime | None = None) -> float | None:
    """Return minutes elapsed since a timestamp."""
    if value is None:
        return None
    effective_now = normalize_datetime(now) or utc_now()
    normalized_value = normalize_datetime(value)
    if normalized_value is None:
        return None
    delta = effective_now - normalized_value
    return round(max(delta.total_seconds(), 0.0) / 60.0, 2)


def expected_store_ids() -> list[str]:
    """
    Return expected hackathon store IDs.

    Store 1 and Store 2 are first-class because the provided dataset contains
    two store folders, each with layout.png and four CCTV videos.
    """
    return [settings.default_store_1_id, settings.default_store_2_id]


def load_latest_events_from_snapshots(db: Session) -> dict[str, StoreLastEvent]:
    """
    Load latest store feed state from StoreHealthSnapshot table.

    The ingestion service updates this table during event ingestion. If the table
    is empty, health falls back to direct event aggregation.
    """
    rows = db.execute(select(StoreHealthSnapshot)).scalars().all()
    result: dict[str, StoreLastEvent] = {}
    for row in rows:
        result[row.store_id] = StoreLastEvent(
            store_id=row.store_id,
            last_event_timestamp=row.last_event_timestamp,
            last_event_id=row.last_event_id,
            total_events_seen=int(row.total_events_seen or 0),
        )
    return result


def load_latest_events_from_events(db: Session) -> dict[str, StoreLastEvent]:
    """
    Compute latest event per store from EventRecord table.

    This is used as a fallback and also catches any stores not yet represented in
    StoreHealthSnapshot.
    """
    store_rows = db.execute(select(EventRecord.store_id).distinct()).scalars().all()
    result: dict[str, StoreLastEvent] = {}

    for store_id in store_rows:
        latest = db.execute(
            select(EventRecord)
            .where(EventRecord.store_id == store_id)
            .order_by(desc(EventRecord.timestamp), desc(EventRecord.id))
            .limit(1)
        ).scalar_one_or_none()

        total_count = db.execute(
            select(func.count(EventRecord.id)).where(EventRecord.store_id == store_id)
        ).scalar_one()

        if latest is not None:
            result[str(store_id)] = StoreLastEvent(
                store_id=str(store_id),
                last_event_timestamp=latest.timestamp,
                last_event_id=latest.event_id,
                total_events_seen=int(total_count or 0),
            )

    return result


def merge_store_last_events(
    snapshots: dict[str, StoreLastEvent],
    direct_events: dict[str, StoreLastEvent],
) -> dict[str, StoreLastEvent]:
    """
    Merge snapshot and direct event latest states.

    Direct event aggregation wins if it has a newer timestamp. This keeps health
    truthful even if snapshot updates are missed.
    """
    merged = dict(snapshots)
    for store_id, direct in direct_events.items():
        existing = merged.get(store_id)
        if existing is None:
            merged[store_id] = direct
            continue

        existing_ts = normalize_datetime(existing.last_event_timestamp)
        direct_ts = normalize_datetime(direct.last_event_timestamp)
        if direct_ts is not None and (existing_ts is None or direct_ts > existing_ts):
            merged[store_id] = direct

    return merged


def evaluate_store_feed_health(
    store_id: str,
    last_event: StoreLastEvent | None,
    now: datetime | None = None,
) -> StoreFeedHealth:
    """Evaluate health status for one store feed."""
    effective_now = normalize_datetime(now) or utc_now()

    if last_event is None or last_event.last_event_timestamp is None:
        return StoreFeedHealth(
            store_id=store_id,
            last_event_timestamp=None,
            status="NO_EVENTS",
            minutes_since_last_event=None,
            warning="No events have been ingested for this store.",
        )

    mins = minutes_since(last_event.last_event_timestamp, effective_now)
    threshold = settings.stale_feed_threshold_minutes

    if mins is not None and mins > threshold:
        return StoreFeedHealth(
            store_id=store_id,
            last_event_timestamp=datetime_to_z(last_event.last_event_timestamp),
            status="STALE_FEED",
            minutes_since_last_event=mins,
            warning=f"No event received for {mins} minutes; stale threshold is {threshold} minutes.",
        )

    return StoreFeedHealth(
        store_id=store_id,
        last_event_timestamp=datetime_to_z(last_event.last_event_timestamp),
        status="OK",
        minutes_since_last_event=mins,
        warning=None,
    )


def determine_overall_status(database_health: dict[str, Any], stores: list[StoreFeedHealth]) -> str:
    """
    Determine overall service health.

    Rules:
        unavailable: database unavailable
        degraded: database degraded OR any stale/no-event store
        ok: database ok and all known stores OK
    """
    db_status = str(database_health.get("status", "unavailable")).lower()
    if db_status == "unavailable":
        return "unavailable"
    if db_status != "ok":
        return "degraded"
    if any(store.status in {"STALE_FEED", "NO_EVENTS"} for store in stores):
        return "degraded"
    return "ok"


# -----------------------------------------------------------------------------
# Public service
# -----------------------------------------------------------------------------

def get_health(*, db: Session) -> HealthResponse:
    """Compute full health response for GET /health."""
    database_health = check_database_health()
    now = utc_now()

    if database_health.get("status") == "unavailable":
        response = HealthResponse(
            status="unavailable",
            app_name=settings.app_name,
            app_version=settings.app_version,
            database=database_health,
            stores=[
                StoreFeedHealth(
                    store_id=store_id,
                    last_event_timestamp=None,
                    status="NO_EVENTS",
                    minutes_since_last_event=None,
                    warning="Store feed health cannot be evaluated because database is unavailable.",
                )
                for store_id in expected_store_ids()
            ],
            generated_at=datetime_to_z(now) or "",
        )
        log_health_status(
            status=response.status,
            database_status=str(database_health.get("status")),
            stale_store_ids=[store.store_id for store in response.stores],
        )
        return response

    try:
        snapshots = load_latest_events_from_snapshots(db)
        direct_events = load_latest_events_from_events(db)
        latest_by_store = merge_store_last_events(snapshots, direct_events)

        all_store_ids = sorted(set(expected_store_ids()) | set(latest_by_store.keys()))
        stores = [
            evaluate_store_feed_health(store_id, latest_by_store.get(store_id), now)
            for store_id in all_store_ids
        ]

        status_value = determine_overall_status(database_health, stores)
        response = HealthResponse(
            status=status_value,  # type: ignore[arg-type]
            app_name=settings.app_name,
            app_version=settings.app_version,
            database=database_health,
            stores=stores,
            generated_at=datetime_to_z(now) or "",
        )

        log_health_status(
            status=response.status,
            database_status=str(database_health.get("status")),
            stale_store_ids=[store.store_id for store in stores if store.status != "OK"],
        )

        logger.info(
            "health_response_computed",
            extra={
                "status": response.status,
                "database_status": database_health.get("status"),
                "store_count": len(stores),
                "stale_or_missing_store_count": len([store for store in stores if store.status != "OK"]),
            },
        )
        return response

    except OperationalError as exc:
        logger.exception("health_database_operational_error")
        raise DatabaseUnavailableError(original_error=exc) from exc
    except SQLAlchemyError as exc:
        logger.exception("health_database_error")
        raise DatabaseUnavailableError("Failed to compute health response.", original_error=exc) from exc


def get_dataset_inventory() -> dict[str, Any]:
    """Return runtime dataset inventory for diagnostics/readiness checks."""
    inventory = settings.dataset_inventory()
    logger.info(
        "dataset_inventory_evaluated",
        extra={
            "data_dir": inventory.get("data_dir"),
            "store_1_video_count": inventory.get("store_1", {}).get("video_count"),
            "store_2_video_count": inventory.get("store_2", {}).get("video_count"),
            "pos_exists": inventory.get("pos_transactions_csv", {}).get("exists"),
            "sample_events_exists": inventory.get("sample_events_jsonl", {}).get("exists"),
        },
    )
    return {
        "data_dir": str(settings.resolved_data_dir),
        "inventory": inventory,
        "generated_at": datetime_to_z(utc_now()),
    }


def health_debug_breakdown(*, db: Session) -> dict[str, Any]:
    """Return detailed health debug info for tests and smoke validation."""
    database_health = check_database_health()
    snapshots = load_latest_events_from_snapshots(db) if database_health.get("status") != "unavailable" else {}
    direct_events = load_latest_events_from_events(db) if database_health.get("status") != "unavailable" else {}
    merged = merge_store_last_events(snapshots, direct_events)

    return {
        "database": database_health,
        "expected_store_ids": expected_store_ids(),
        "snapshot_store_ids": sorted(snapshots.keys()),
        "direct_event_store_ids": sorted(direct_events.keys()),
        "merged_store_ids": sorted(merged.keys()),
        "stale_feed_threshold_minutes": settings.stale_feed_threshold_minutes,
        "stores": {
            store_id: {
                "last_event_timestamp": datetime_to_z(item.last_event_timestamp),
                "last_event_id": item.last_event_id,
                "total_events_seen": item.total_events_seen,
            }
            for store_id, item in merged.items()
        },
    }
