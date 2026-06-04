"""
Event ingestion service for the Store Intelligence API.

Hackathon requirements implemented here:
    - POST /events/ingest accepts batches up to 500 events.
    - Validates every event against the required challenge schema.
    - Supports partial success: valid events are stored even if some fail.
    - Idempotent by event_id: duplicate payload retries do not create duplicate rows.
    - Returns structured per-record failures for invalid events.
    - Updates store health snapshot for stale-feed checks.
    - Writes ingestion audit rows for production-readiness/debugging.
    - Converts database failures into structured 503-compatible AppError responses.

Important API design:
    FastAPI request-body validation should not use EventsIngestRequest directly for
    /events/ingest if partial success is required. The route should accept raw
    dict/list payload and call ingest_raw_events_payload(...). This lets this
    service validate events one by one and report partial failures instead of
    rejecting the whole request at framework level.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import settings
from app.errors import (
    DatabaseUnavailableError,
    ErrorCode,
    IngestBatchTooLargeError,
    InvalidEventSchemaError,
    build_partial_failure,
)
from app.logging_config import (
    get_logger,
    get_trace_id,
    log_ingestion_summary,
    update_event_count_context,
    update_store_context,
)
from app.models import EventRecord, IngestionBatch, IngestionStatus, StoreHealthSnapshot
from app.schemas import EventIn, EventsIngestResponse, IngestFailure

logger = get_logger(__name__)


@dataclass(slots=True)
class ValidatedEventItem:
    """Internal representation of one validated event and its input index."""

    index: int
    event: EventIn


@dataclass(slots=True)
class IngestionComputation:
    """Internal ingestion computation result before DB commit."""

    valid_items: list[ValidatedEventItem]
    failures: list[IngestFailure]
    requested_count: int


# -----------------------------------------------------------------------------
# Payload extraction / validation
# -----------------------------------------------------------------------------

def extract_events_array(raw_payload: Any) -> list[Any]:
    """
    Extract events list from supported request shapes.

    Supported shapes:
        1. {"events": [...]}   # recommended API shape
        2. [...]               # direct JSON array, useful for JSONL/pipeline tools

    Raises:
        InvalidEventSchemaError for unsupported shapes.
    """
    if isinstance(raw_payload, dict):
        if "events" not in raw_payload:
            raise InvalidEventSchemaError(
                "Request body must contain an 'events' array.",
            )
        events = raw_payload.get("events")
    elif isinstance(raw_payload, list):
        events = raw_payload
    else:
        raise InvalidEventSchemaError(
            "Request body must be either an object with an 'events' array or a JSON array of events.",
        )

    if not isinstance(events, list):
        raise InvalidEventSchemaError("The 'events' field must be an array.")

    if len(events) == 0:
        raise InvalidEventSchemaError("The ingest batch must contain at least one event.")

    if len(events) > settings.max_ingest_batch_size:
        raise IngestBatchTooLargeError(
            actual_count=len(events),
            max_count=settings.max_ingest_batch_size,
        )

    return events


def _field_from_validation_error(error: dict[str, Any]) -> str | None:
    loc = error.get("loc") or []
    filtered = [str(part) for part in loc if part not in {"body", "events"}]
    return ".".join(filtered) if filtered else None


def _event_id_from_raw(raw: Any) -> str | None:
    if isinstance(raw, dict):
        value = raw.get("event_id")
        if value is not None:
            return str(value)
    return None


def validate_events_individually(raw_events: Iterable[Any]) -> IngestionComputation:
    """
    Validate events one-by-one to support partial success.

    Returns valid EventIn objects plus structured failures for invalid rows.
    """
    valid_items: list[ValidatedEventItem] = []
    failures: list[IngestFailure] = []
    requested_count = 0

    for index, raw_event in enumerate(raw_events):
        requested_count += 1
        try:
            if not isinstance(raw_event, dict):
                failures.append(
                    IngestFailure(
                        index=index,
                        event_id=None,
                        error_code=ErrorCode.INVALID_EVENT_SCHEMA.value,
                        message="Each event must be a JSON object.",
                        field=None,
                        hint="Send objects matching the challenge event schema.",
                    )
                )
                continue

            event = EventIn.model_validate(raw_event)
            valid_items.append(ValidatedEventItem(index=index, event=event))

        except ValidationError as exc:
            event_id = _event_id_from_raw(raw_event)
            errors = exc.errors()
            if not errors:
                failures.append(
                    IngestFailure(
                        index=index,
                        event_id=event_id,
                        error_code=ErrorCode.INVALID_EVENT_SCHEMA.value,
                        message="Event validation failed.",
                        hint="Check required fields and event schema.",
                    )
                )
                continue

            for error in errors:
                failures.append(
                    IngestFailure(
                        index=index,
                        event_id=event_id,
                        error_code=ErrorCode.INVALID_EVENT_SCHEMA.value,
                        message=str(error.get("msg", "Event validation failed.")),
                        field=_field_from_validation_error(error),
                        hint=(
                            "Verify event_id, store_id, camera_id, visitor_id, event_type, "
                            "timestamp, zone_id, dwell_ms, is_staff, confidence, and metadata."
                        ),
                    )
                )
        except Exception as exc:  # defensive: never let one malformed row kill batch
            failures.append(
                IngestFailure(
                    index=index,
                    event_id=_event_id_from_raw(raw_event),
                    error_code=ErrorCode.INVALID_EVENT_SCHEMA.value,
                    message=f"Unexpected validation error: {exc.__class__.__name__}",
                    hint="Inspect this event row for unsupported data types or invalid JSON values.",
                )
            )

    return IngestionComputation(
        valid_items=valid_items,
        failures=failures,
        requested_count=requested_count,
    )


# -----------------------------------------------------------------------------
# Duplicate detection / persistence
# -----------------------------------------------------------------------------

def _existing_event_ids(db: Session, event_ids: list[str]) -> set[str]:
    """Return set of event_ids already present in DB."""
    if not event_ids:
        return set()

    existing: set[str] = set()
    # SQLite has parameter limits; chunk defensively.
    chunk_size = 400
    for start in range(0, len(event_ids), chunk_size):
        chunk = event_ids[start : start + chunk_size]
        rows = db.execute(select(EventRecord.event_id).where(EventRecord.event_id.in_(chunk))).scalars().all()
        existing.update(str(row) for row in rows)
    return existing


def _update_store_health_snapshots(db: Session, accepted_records: list[EventRecord]) -> None:
    """Update per-store last event metadata after successful insert."""
    if not accepted_records:
        return

    latest_by_store: dict[str, EventRecord] = {}
    counts_by_store: dict[str, int] = {}

    for record in accepted_records:
        counts_by_store[record.store_id] = counts_by_store.get(record.store_id, 0) + 1
        current = latest_by_store.get(record.store_id)
        if current is None or record.timestamp > current.timestamp:
            latest_by_store[record.store_id] = record

    for store_id, latest in latest_by_store.items():
        snapshot = db.execute(
            select(StoreHealthSnapshot).where(StoreHealthSnapshot.store_id == store_id)
        ).scalar_one_or_none()

        if snapshot is None:
            snapshot = StoreHealthSnapshot(store_id=store_id)
            db.add(snapshot)

        snapshot.last_event_timestamp = latest.timestamp
        snapshot.last_event_id = latest.event_id
        snapshot.total_events_seen = int(snapshot.total_events_seen or 0) + counts_by_store.get(store_id, 0)
        snapshot.status = "OK"
        snapshot.set_warnings([])


def _create_ingestion_batch(
    *,
    requested_count: int,
    accepted_count: int,
    rejected_count: int,
    duplicate_count: int,
    store_ids: list[str],
    failures: list[IngestFailure],
    latency_ms: float,
) -> IngestionBatch:
    """Create an ingestion audit ORM object."""
    if rejected_count == 0:
        status_value = IngestionStatus.SUCCESS.value
    elif accepted_count > 0 or duplicate_count > 0:
        status_value = IngestionStatus.PARTIAL_SUCCESS.value
    else:
        status_value = IngestionStatus.FAILED.value

    batch = IngestionBatch(
        trace_id=get_trace_id(),
        status=status_value,
        requested_count=requested_count,
        accepted_count=accepted_count,
        rejected_count=rejected_count,
        duplicate_count=duplicate_count,
        latency_ms=latency_ms,
    )
    batch.set_store_ids(store_ids)
    batch.set_errors([failure.model_dump(mode="json") for failure in failures[:100]])
    return batch


def ingest_validated_events(
    *,
    db: Session,
    computation: IngestionComputation,
    started_at: float,
) -> EventsIngestResponse:
    """
    Persist validated events and return ingestion response.

    Duplicates are counted as duplicate_count and not treated as rejected events,
    because idempotent retry is expected behaviour.
    """
    valid_items = computation.valid_items
    failures = list(computation.failures)

    event_ids = [item.event.event_id for item in valid_items]
    duplicate_ids = _existing_event_ids(db, event_ids)

    records_to_insert: list[EventRecord] = []
    duplicate_count = 0

    for item in valid_items:
        if item.event.event_id in duplicate_ids:
            duplicate_count += 1
            continue
        records_to_insert.append(EventRecord.from_event_payload(item.event.to_record_payload()))

    accepted_count = len(records_to_insert)
    rejected_count = len(failures)
    store_ids = sorted({item.event.store_id for item in valid_items})

    try:
        for record in records_to_insert:
            db.add(record)

        # Flush catches DB-level constraints before writing batch audit.
        if records_to_insert:
            db.flush()
            _update_store_health_snapshots(db, records_to_insert)

        latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
        batch = _create_ingestion_batch(
            requested_count=computation.requested_count,
            accepted_count=accepted_count,
            rejected_count=rejected_count,
            duplicate_count=duplicate_count,
            store_ids=store_ids,
            failures=failures,
            latency_ms=latency_ms,
        )
        db.add(batch)
        db.commit()
        db.refresh(batch)

    except IntegrityError as exc:
        # Race-condition safe fallback: if another request inserted same event_id
        # between duplicate check and flush, rollback and retry once as duplicate-aware.
        db.rollback()
        logger.warning(
            "ingestion_integrity_conflict_retrying_as_idempotent",
            extra={"error": str(exc)},
        )
        return _retry_after_integrity_conflict(
            db=db,
            computation=computation,
            started_at=started_at,
            previous_failures=failures,
        )
    except OperationalError as exc:
        db.rollback()
        logger.exception("ingestion_database_operational_error")
        raise DatabaseUnavailableError(original_error=exc) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("ingestion_database_error")
        raise DatabaseUnavailableError("Failed to ingest events into database.", original_error=exc) from exc

    log_ingestion_summary(
        accepted_count=accepted_count,
        rejected_count=rejected_count,
        duplicate_count=duplicate_count,
        store_ids=store_ids,
        latency_ms=round((time.perf_counter() - started_at) * 1000, 2),
    )

    if store_ids:
        update_store_context(store_ids[0] if len(store_ids) == 1 else ",".join(store_ids))

    return EventsIngestResponse(
        success=rejected_count == 0,
        accepted_count=accepted_count,
        rejected_count=rejected_count,
        duplicate_count=duplicate_count,
        batch_id=batch.batch_id,
        trace_id=get_trace_id(),
        failures=failures,
    )


def _retry_after_integrity_conflict(
    *,
    db: Session,
    computation: IngestionComputation,
    started_at: float,
    previous_failures: list[IngestFailure],
) -> EventsIngestResponse:
    """Retry ingestion once after unique constraint race condition."""
    event_ids = [item.event.event_id for item in computation.valid_items]
    duplicate_ids = _existing_event_ids(db, event_ids)

    records_to_insert: list[EventRecord] = []
    duplicate_count = 0
    for item in computation.valid_items:
        if item.event.event_id in duplicate_ids:
            duplicate_count += 1
        else:
            records_to_insert.append(EventRecord.from_event_payload(item.event.to_record_payload()))

    accepted_count = len(records_to_insert)
    rejected_count = len(previous_failures)
    store_ids = sorted({item.event.store_id for item in computation.valid_items})

    try:
        for record in records_to_insert:
            db.add(record)
        if records_to_insert:
            db.flush()
            _update_store_health_snapshots(db, records_to_insert)

        latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
        batch = _create_ingestion_batch(
            requested_count=computation.requested_count,
            accepted_count=accepted_count,
            rejected_count=rejected_count,
            duplicate_count=duplicate_count,
            store_ids=store_ids,
            failures=previous_failures,
            latency_ms=latency_ms,
        )
        db.add(batch)
        db.commit()
        db.refresh(batch)
    except OperationalError as exc:
        db.rollback()
        raise DatabaseUnavailableError(original_error=exc) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        raise DatabaseUnavailableError("Failed to ingest events after duplicate retry.", original_error=exc) from exc

    log_ingestion_summary(
        accepted_count=accepted_count,
        rejected_count=rejected_count,
        duplicate_count=duplicate_count,
        store_ids=store_ids,
        latency_ms=round((time.perf_counter() - started_at) * 1000, 2),
    )

    return EventsIngestResponse(
        success=rejected_count == 0,
        accepted_count=accepted_count,
        rejected_count=rejected_count,
        duplicate_count=duplicate_count,
        batch_id=batch.batch_id,
        trace_id=get_trace_id(),
        failures=previous_failures,
    )


# -----------------------------------------------------------------------------
# Public service functions used by API/routes/tests/scripts
# -----------------------------------------------------------------------------

def ingest_raw_events_payload(*, db: Session, raw_payload: Any) -> EventsIngestResponse:
    """
    Main ingestion entry point for POST /events/ingest.

    Args:
        db: SQLAlchemy session.
        raw_payload: JSON request body as dict/list.

    Returns:
        EventsIngestResponse with accepted/rejected/duplicate counts.
    """
    started_at = time.perf_counter()
    raw_events = extract_events_array(raw_payload)
    update_event_count_context(len(raw_events))

    computation = validate_events_individually(raw_events)
    return ingest_validated_events(db=db, computation=computation, started_at=started_at)


def validate_raw_events_payload(raw_payload: Any) -> dict[str, Any]:
    """
    Validate raw events without persisting them.

    Useful for scripts, tests, and possible /events/validate endpoint.
    """
    raw_events = extract_events_array(raw_payload)
    computation = validate_events_individually(raw_events)
    return {
        "success": len(computation.failures) == 0,
        "checked_count": computation.requested_count,
        "valid_count": len(computation.valid_items),
        "invalid_count": len(computation.failures),
        "failures": [failure.model_dump(mode="json") for failure in computation.failures],
    }


def get_ingestion_batch_by_id(*, db: Session, batch_id: str) -> dict[str, Any] | None:
    """Return ingestion batch audit record by batch_id."""
    batch = db.execute(select(IngestionBatch).where(IngestionBatch.batch_id == batch_id)).scalar_one_or_none()
    return batch.to_dict() if batch else None


def get_ingestion_summary(*, db: Session) -> dict[str, Any]:
    """Return high-level ingestion summary for diagnostics."""
    total_events = db.execute(select(func.count(EventRecord.id))).scalar_one()
    total_batches = db.execute(select(func.count(IngestionBatch.id))).scalar_one()
    latest_batch = db.execute(
        select(IngestionBatch).order_by(IngestionBatch.created_at.desc()).limit(1)
    ).scalar_one_or_none()

    store_rows = db.execute(select(EventRecord.store_id).distinct()).scalars().all()
    return {
        "total_events": int(total_events or 0),
        "total_batches": int(total_batches or 0),
        "stores": sorted(str(store_id) for store_id in store_rows),
        "latest_batch": latest_batch.to_dict() if latest_batch else None,
    }


def ingest_events_from_jsonl_lines(*, db: Session, lines: Iterable[str]) -> EventsIngestResponse:
    """
    Convenience helper for ingesting JSONL event streams from pipeline output.

    Invalid JSON lines become per-record validation failures instead of crashing
    the whole ingest. This is useful for local smoke tests and README commands.
    """
    import json

    raw_events: list[Any] = []
    parse_failures: list[IngestFailure] = []

    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw_events.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            parse_failures.append(
                IngestFailure(
                    index=index,
                    event_id=None,
                    error_code=ErrorCode.INVALID_EVENT_SCHEMA.value,
                    message=f"Invalid JSONL line: {exc.msg}",
                    hint="Ensure each line is one valid JSON event object.",
                )
            )

    started_at = time.perf_counter()
    if len(raw_events) > settings.max_ingest_batch_size:
        raise IngestBatchTooLargeError(len(raw_events), settings.max_ingest_batch_size)

    computation = validate_events_individually(raw_events)
    computation.failures.extend(parse_failures)
    computation.requested_count += len(parse_failures)
    update_event_count_context(computation.requested_count)
    return ingest_validated_events(db=db, computation=computation, started_at=started_at)
