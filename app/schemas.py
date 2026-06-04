"""
Pydantic schemas for the Store Intelligence API.

Hackathon requirements covered:
    - Strict event schema validation for POST /events/ingest.
    - Support for batches up to the configured max size.
    - Event type catalogue from the problem statement.
    - ISO-8601 UTC timestamp normalization.
    - Confidence is retained and validated instead of silently suppressing events.
    - Metadata supports queue_depth, sku_zone, session_seq, session_id, frame_index,
      source_file, and extensible CV/debug fields.
    - Response schemas for metrics, funnel, heatmap, anomalies, health, and ingest.

The schemas intentionally accept the exact challenge field names:
    event_id, store_id, camera_id, visitor_id, event_type, timestamp, zone_id,
    dwell_ms, is_staff, confidence, metadata
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.config import settings
from app.models import AnomalySeverity, EventType


# -----------------------------------------------------------------------------
# Common helpers
# -----------------------------------------------------------------------------

_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:\- ]{1,128}$")
_EVENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:\-]{1,128}$")


def normalize_utc_datetime(value: datetime | str) -> datetime:
    """
    Normalize datetime input to timezone-aware UTC datetime.

    Accepted examples:
        2026-03-03T14:22:10Z
        2026-03-03T14:22:10+00:00
        datetime(..., tzinfo=timezone.utc)
    """
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("timestamp cannot be empty")
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError("timestamp must be ISO-8601, for example 2026-03-03T14:22:10Z") from exc
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise ValueError("timestamp must be a datetime or ISO-8601 string")

    if parsed.tzinfo is None:
        # Treat naive timestamps as UTC to keep event processing deterministic.
        parsed = parsed.replace(tzinfo=timezone.utc)

    return parsed.astimezone(timezone.utc)


def datetime_to_z(value: datetime | None) -> str | None:
    """Serialize datetime to ISO-8601 Z format."""
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def validate_identifier(value: str, field_name: str, *, allow_spaces: bool = True) -> str:
    """Validate compact IDs used by store/camera/visitor/zone fields."""
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field_name} cannot be empty")
    pattern = _ID_PATTERN if allow_spaces else _EVENT_ID_PATTERN
    if not pattern.match(text):
        raise ValueError(
            f"{field_name} contains unsupported characters; use letters, numbers, _, -, ., :, and spaces only"
        )
    return text


def generate_event_id() -> str:
    """Generate UUID4 event ID when pipeline asks schemas to create one."""
    return str(uuid.uuid4())


# -----------------------------------------------------------------------------
# Event schemas
# -----------------------------------------------------------------------------

class EventMetadata(BaseModel):
    """
    Metadata object attached to every behavioural event.

    The challenge explicitly names queue_depth, sku_zone and session_seq. This
    schema also allows operational/debug fields needed to defend the detection
    pipeline in follow-up questions.
    """

    model_config = ConfigDict(extra="allow")

    queue_depth: int | None = Field(default=None, ge=0, description="Queue depth for billing events.")
    sku_zone: str | None = Field(default=None, description="Product/category zone from layout.")
    session_seq: int | None = Field(default=None, ge=0, description="Ordinal position in visitor session.")
    session_id: str | None = Field(default=None, description="Session identifier; defaults to visitor-scoped if omitted.")
    source_file: str | None = Field(default=None, description="Video/sample file that produced event.")
    frame_index: int | None = Field(default=None, ge=0, description="Video frame index used for traceability.")
    bbox: list[float] | None = Field(default=None, description="Optional bounding box [x1,y1,x2,y2].")
    centroid: list[float] | None = Field(default=None, description="Optional centroid [x,y].")
    track_id: str | int | None = Field(default=None, description="Tracker/Re-ID internal ID.")
    detector: str | None = Field(default=None, description="Detector name/version.")
    layout_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    notes: str | None = Field(default=None, max_length=1000)

    @field_validator("sku_zone", "session_id", "source_file", "detector", mode="before")
    @classmethod
    def _strip_optional_text(cls, value: Any) -> Any:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @field_validator("bbox")
    @classmethod
    def _validate_bbox(cls, value: list[float] | None) -> list[float] | None:
        if value is None:
            return None
        if len(value) != 4:
            raise ValueError("bbox must contain exactly four numbers: [x1, y1, x2, y2]")
        x1, y1, x2, y2 = [float(v) for v in value]
        if x2 < x1 or y2 < y1:
            raise ValueError("bbox coordinates must satisfy x2 >= x1 and y2 >= y1")
        return [x1, y1, x2, y2]

    @field_validator("centroid")
    @classmethod
    def _validate_centroid(cls, value: list[float] | None) -> list[float] | None:
        if value is None:
            return None
        if len(value) != 2:
            raise ValueError("centroid must contain exactly two numbers: [x, y]")
        return [float(value[0]), float(value[1])]


class EventIn(BaseModel):
    """Input schema for one behavioural event."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    event_id: str = Field(..., description="Globally unique event ID, usually UUID4.")
    store_id: str = Field(..., description="Store ID, for example STORE_BLR_002.")
    camera_id: str = Field(..., description="Camera ID that produced the event.")
    visitor_id: str = Field(..., description="Re-ID visitor token unique per visitor/session logic.")
    event_type: EventType = Field(..., description="Behavioural event type.")
    timestamp: datetime = Field(..., description="ISO-8601 UTC event timestamp.")
    zone_id: str | None = Field(default=None, description="Named zone from layout, if applicable.")
    dwell_ms: int | None = Field(default=None, ge=0, description="Dwell duration in milliseconds.")
    is_staff: bool = Field(default=False, description="True if event belongs to staff and excluded from customer metrics.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence. Low confidence is retained, not suppressed.")
    metadata: EventMetadata = Field(default_factory=EventMetadata)

    @field_validator("event_id")
    @classmethod
    def _validate_event_id(cls, value: str) -> str:
        return validate_identifier(value, "event_id", allow_spaces=False)

    @field_validator("store_id")
    @classmethod
    def _validate_store_id(cls, value: str) -> str:
        return validate_identifier(value, "store_id", allow_spaces=False)

    @field_validator("camera_id")
    @classmethod
    def _validate_camera_id(cls, value: str) -> str:
        return validate_identifier(value, "camera_id", allow_spaces=True)

    @field_validator("visitor_id")
    @classmethod
    def _validate_visitor_id(cls, value: str) -> str:
        return validate_identifier(value, "visitor_id", allow_spaces=False)

    @field_validator("zone_id")
    @classmethod
    def _validate_zone_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_identifier(value, "zone_id", allow_spaces=True)

    @field_validator("timestamp", mode="before")
    @classmethod
    def _normalize_timestamp(cls, value: datetime | str) -> datetime:
        return normalize_utc_datetime(value)

    @model_validator(mode="after")
    def _validate_event_semantics(self) -> "EventIn":
        event_type = EventType(self.event_type)

        zone_required = {
            EventType.ZONE_ENTER,
            EventType.ZONE_EXIT,
            EventType.ZONE_DWELL,
            EventType.BILLING_QUEUE_JOIN,
            EventType.BILLING_QUEUE_ABANDON,
        }
        if event_type in zone_required and not self.zone_id:
            raise ValueError(f"zone_id is required for {event_type.value}")

        if event_type == EventType.ZONE_DWELL:
            if self.dwell_ms is None:
                raise ValueError("dwell_ms is required for ZONE_DWELL")
            min_dwell_ms = settings.zone_dwell_threshold_seconds * 1000
            if self.dwell_ms < min_dwell_ms:
                raise ValueError(f"ZONE_DWELL requires dwell_ms >= {min_dwell_ms}")

        if event_type != EventType.ZONE_DWELL and self.dwell_ms is not None and self.dwell_ms < 0:
            raise ValueError("dwell_ms cannot be negative")

        if event_type == EventType.BILLING_QUEUE_JOIN:
            if self.metadata.queue_depth is None:
                raise ValueError("metadata.queue_depth is required for BILLING_QUEUE_JOIN")
            if self.metadata.queue_depth <= 0:
                raise ValueError("metadata.queue_depth must be > 0 for BILLING_QUEUE_JOIN")

        if event_type == EventType.BILLING_QUEUE_ABANDON and not self.zone_id:
            raise ValueError("zone_id is required for BILLING_QUEUE_ABANDON")

        return self

    def to_record_payload(self) -> dict[str, Any]:
        """Return dict suitable for EventRecord.from_event_payload."""
        return self.model_dump(mode="python")

    def to_json_event(self) -> dict[str, Any]:
        """Return challenge-schema JSON-friendly event."""
        data = self.model_dump(mode="json")
        data["timestamp"] = datetime_to_z(self.timestamp)
        return data


class EventOut(EventIn):
    """Output schema for one event."""

    created_at: datetime | None = None


class EventsIngestRequest(BaseModel):
    """Batch ingest request."""

    model_config = ConfigDict(extra="forbid")

    events: list[EventIn] = Field(..., min_length=1, description="Events to ingest; max configured as 500.")

    @field_validator("events")
    @classmethod
    def _validate_batch_size(cls, value: list[EventIn]) -> list[EventIn]:
        if len(value) > settings.max_ingest_batch_size:
            raise ValueError(f"Maximum ingest batch size is {settings.max_ingest_batch_size}")
        return value


class IngestFailure(BaseModel):
    index: int
    event_id: str | None = None
    error_code: str
    message: str
    field: str | None = None
    hint: str | None = None


class EventsIngestResponse(BaseModel):
    success: bool
    accepted_count: int
    rejected_count: int
    duplicate_count: int = 0
    batch_id: str | None = None
    trace_id: str | None = None
    failures: list[IngestFailure] = Field(default_factory=list)


# -----------------------------------------------------------------------------
# POS schemas
# -----------------------------------------------------------------------------

class POSTransactionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    store_id: str
    transaction_id: str
    timestamp: datetime
    basket_value_inr: float = Field(..., ge=0.0)
    source_file: str | None = None

    @field_validator("store_id")
    @classmethod
    def _validate_store_id(cls, value: str) -> str:
        return validate_identifier(value, "store_id", allow_spaces=False)

    @field_validator("transaction_id")
    @classmethod
    def _validate_transaction_id(cls, value: str) -> str:
        return validate_identifier(value, "transaction_id", allow_spaces=False)

    @field_validator("timestamp", mode="before")
    @classmethod
    def _normalize_timestamp(cls, value: datetime | str) -> datetime:
        return normalize_utc_datetime(value)


class POSTransactionOut(POSTransactionIn):
    pass


# -----------------------------------------------------------------------------
# Metrics schemas
# -----------------------------------------------------------------------------

class ZoneDwellMetric(BaseModel):
    zone_id: str
    avg_dwell_ms: float
    visit_count: int


class StoreMetricsResponse(BaseModel):
    store_id: str
    unique_visitors: int
    converted_visitors: int
    conversion_rate: float
    avg_dwell_by_zone: dict[str, float]
    queue_depth: int
    abandonment_rate: float
    total_events: int
    staff_events_excluded: int
    last_event_timestamp: str | None
    generated_at: str


# -----------------------------------------------------------------------------
# Funnel schemas
# -----------------------------------------------------------------------------

class FunnelStage(BaseModel):
    stage: Literal["ENTRY", "ZONE_VISIT", "BILLING_QUEUE", "PURCHASE"]
    count: int
    drop_off_from_previous: int
    drop_off_percent_from_previous: float


class StoreFunnelResponse(BaseModel):
    store_id: str
    stages: list[FunnelStage]
    session_count: int
    reentry_count: int
    staff_sessions_excluded: int
    generated_at: str


# -----------------------------------------------------------------------------
# Heatmap schemas
# -----------------------------------------------------------------------------

class HeatmapZone(BaseModel):
    zone_id: str
    visit_count: int
    avg_dwell_ms: float
    normalized_score: float = Field(..., ge=0.0, le=100.0)
    confidence: Literal["HIGH", "LOW"]
    confidence_reason: str | None = None


class StoreHeatmapResponse(BaseModel):
    store_id: str
    zones: list[HeatmapZone]
    session_count: int
    low_confidence: bool
    generated_at: str


# -----------------------------------------------------------------------------
# Anomaly schemas
# -----------------------------------------------------------------------------

class AnomalyType(str, Enum):
    BILLING_QUEUE_SPIKE = "BILLING_QUEUE_SPIKE"
    CONVERSION_DROP = "CONVERSION_DROP"
    ZONE_DEAD_SPOT = "ZONE_DEAD_SPOT"
    STALE_FEED = "STALE_FEED"


class StoreAnomaly(BaseModel):
    type: AnomalyType | str
    severity: AnomalySeverity | str
    message: str
    triggering_event_ids: list[str] = Field(default_factory=list)
    metric_value: float | None = None
    threshold_value: float | None = None
    detected_at: str


class StoreAnomaliesResponse(BaseModel):
    store_id: str
    anomalies: list[StoreAnomaly]
    active_count: int
    generated_at: str


# -----------------------------------------------------------------------------
# Health / system schemas
# -----------------------------------------------------------------------------

class StoreFeedHealth(BaseModel):
    store_id: str
    last_event_timestamp: str | None
    status: Literal["OK", "STALE_FEED", "NO_EVENTS"]
    minutes_since_last_event: float | None = None
    warning: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    app_name: str
    app_version: str
    database: dict[str, Any]
    stores: list[StoreFeedHealth]
    generated_at: str


class DatasetInventoryResponse(BaseModel):
    data_dir: str
    inventory: dict[str, Any]
    generated_at: str


# -----------------------------------------------------------------------------
# Generic API schemas
# -----------------------------------------------------------------------------

class MessageResponse(BaseModel):
    success: bool = True
    message: str
    trace_id: str | None = None


class ValidationResponse(BaseModel):
    success: bool
    checked_count: int
    valid_count: int
    invalid_count: int
    failures: list[IngestFailure] = Field(default_factory=list)


# -----------------------------------------------------------------------------
# Factory helpers used by services/tests
# -----------------------------------------------------------------------------

def event_from_raw(raw: dict[str, Any]) -> EventIn:
    """Validate a raw dict into EventIn."""
    return EventIn.model_validate(raw)


def events_request_from_raw(raw: Any) -> EventsIngestRequest:
    """
    Validate raw ingest request.

    Supports both shapes for convenience:
        {"events": [...]}        # API shape
        [...]                    # JSONL/pipeline shape converted to request
    """
    if isinstance(raw, list):
        raw = {"events": raw}
    return EventsIngestRequest.model_validate(raw)


def serialize_event_for_jsonl(event: EventIn | dict[str, Any]) -> str:
    """Serialize one event as compact JSONL line."""
    import json

    if isinstance(event, EventIn):
        payload = event.to_json_event()
    else:
        payload = EventIn.model_validate(event).to_json_event()
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
