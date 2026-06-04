"""
SQLAlchemy ORM models for the Store Intelligence API.

Hackathon requirements supported by these models:
    - Schema-compliant behavioural event storage.
    - Idempotent ingestion through unique event_id.
    - Store/camera/visitor/session query indexes for metrics and funnel APIs.
    - POS transaction persistence for 5-minute conversion correlation.
    - Health endpoint support via last event timestamp per store.
    - Structured ingestion audit records for debugging partial success.

Important design note:
    The challenge event schema contains a field named "metadata". SQLAlchemy
    reserves the attribute name metadata on declarative models, so this module
    stores event metadata in the database column "metadata" while exposing the
    Python attribute as metadata_json.

Brutal production note:
    Do not define the same index twice. IngestionBatch.trace_id is indexed only
    through __table_args__ using ix_ingestion_batches_trace_id. Keeping both
    index=True and an explicit Index with the same generated name causes SQLite
    startup failure: "index ix_ingestion_batches_trace_id already exists".
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


# -----------------------------------------------------------------------------
# Enumerations
# -----------------------------------------------------------------------------

class EventType(str, Enum):
    """Supported behavioural event types from the challenge statement."""

    ENTRY = "ENTRY"
    EXIT = "EXIT"
    ZONE_ENTER = "ZONE_ENTER"
    ZONE_EXIT = "ZONE_EXIT"
    ZONE_DWELL = "ZONE_DWELL"
    BILLING_QUEUE_JOIN = "BILLING_QUEUE_JOIN"
    BILLING_QUEUE_ABANDON = "BILLING_QUEUE_ABANDON"
    REENTRY = "REENTRY"


class IngestionStatus(str, Enum):
    """Status of an ingest request/batch."""

    SUCCESS = "SUCCESS"
    PARTIAL_SUCCESS = "PARTIAL_SUCCESS"
    FAILED = "FAILED"


class AnomalySeverity(str, Enum):
    """Severity values expected by the anomaly endpoint."""

    INFO = "INFO"
    WARN = "WARN"
    CRITICAL = "CRITICAL"


VALID_EVENT_TYPES = tuple(event_type.value for event_type in EventType)
VALID_ANOMALY_SEVERITIES = tuple(severity.value for severity in AnomalySeverity)


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def utc_now() -> datetime:
    """Return timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    """Return a UUID4 string."""
    return str(uuid.uuid4())


def _json_dumps(value: Any) -> str:
    """Serialize JSON consistently for DB text columns."""
    if value is None:
        return "{}"
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _json_loads(value: str | None) -> Any:
    """Deserialize JSON from DB text columns safely."""
    if not value:
        return {}
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return {}


# -----------------------------------------------------------------------------
# ORM Models
# -----------------------------------------------------------------------------

class EventRecord(Base):
    """
    Behavioural event emitted by the detection pipeline.

    This table is the primary source for:
        - /stores/{id}/metrics
        - /stores/{id}/funnel
        - /stores/{id}/heatmap
        - /stores/{id}/anomalies
        - /health stale-feed checks

    Idempotency:
        event_id is globally unique. Re-sending the same event payload must not
        create duplicate rows.
    """

    __tablename__ = "events"
    __table_args__ = (
        UniqueConstraint("event_id", name="uq_events_event_id"),
        CheckConstraint("confidence >= 0.0 AND confidence <= 1.0", name="ck_events_confidence_range"),
        CheckConstraint("dwell_ms IS NULL OR dwell_ms >= 0", name="ck_events_dwell_non_negative"),
        Index("ix_events_store_timestamp", "store_id", "timestamp"),
        Index("ix_events_store_type_timestamp", "store_id", "event_type", "timestamp"),
        Index("ix_events_store_visitor", "store_id", "visitor_id"),
        Index("ix_events_store_session", "store_id", "session_id"),
        Index("ix_events_store_zone", "store_id", "zone_id"),
        Index("ix_events_camera_timestamp", "camera_id", "timestamp"),
        Index("ix_events_staff_store", "store_id", "is_staff"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    event_id: Mapped[str] = mapped_column(String(64), nullable=False)
    store_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    camera_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    visitor_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)

    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    zone_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    dwell_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_staff: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)

    # Additional normalized fields derived from metadata/pipeline for fast queries.
    session_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    session_seq: Mapped[int | None] = mapped_column(Integer, nullable=True)
    queue_depth: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sku_zone: Mapped[str | None] = mapped_column(String(128), nullable=True)
    source_file: Mapped[str | None] = mapped_column(String(512), nullable=True)
    frame_index: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # DB column must be named metadata to match challenge schema concept.
    metadata_json: Mapped[str] = mapped_column("metadata", Text, nullable=False, default="{}")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )

    def metadata_dict(self) -> dict[str, Any]:
        """Return metadata as a dictionary."""
        loaded = _json_loads(self.metadata_json)
        return loaded if isinstance(loaded, dict) else {}

    def set_metadata(self, metadata: dict[str, Any] | None) -> None:
        """Serialize and set metadata_json."""
        self.metadata_json = _json_dumps(metadata or {})

    def to_event_dict(self) -> dict[str, Any]:
        """Return API/event-schema-compatible dictionary."""
        metadata = self.metadata_dict()
        return {
            "event_id": self.event_id,
            "store_id": self.store_id,
            "camera_id": self.camera_id,
            "visitor_id": self.visitor_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp.isoformat().replace("+00:00", "Z") if self.timestamp else None,
            "zone_id": self.zone_id,
            "dwell_ms": self.dwell_ms,
            "is_staff": self.is_staff,
            "confidence": self.confidence,
            "metadata": metadata,
        }

    @classmethod
    def from_event_payload(cls, payload: dict[str, Any]) -> "EventRecord":
        """
        Create EventRecord from a validated event payload dictionary.

        The schemas layer performs strict validation. This method focuses on
        normalized persistence fields.
        """
        metadata = payload.get("metadata") or {}
        timestamp = payload.get("timestamp")

        if isinstance(timestamp, str):
            normalized = timestamp.replace("Z", "+00:00")
            timestamp_dt = datetime.fromisoformat(normalized)
        else:
            timestamp_dt = timestamp

        session_id = metadata.get("session_id") or metadata.get("session")
        if not session_id:
            # Session default is visitor-scoped. Funnel logic can still dedupe re-entry.
            session_id = f"{payload.get('store_id')}:{payload.get('visitor_id')}"

        record = cls(
            event_id=str(payload["event_id"]),
            store_id=str(payload["store_id"]),
            camera_id=str(payload["camera_id"]),
            visitor_id=str(payload["visitor_id"]),
            event_type=str(payload["event_type"]),
            timestamp=timestamp_dt,
            zone_id=payload.get("zone_id"),
            dwell_ms=payload.get("dwell_ms"),
            is_staff=bool(payload.get("is_staff", False)),
            confidence=float(payload.get("confidence", 1.0)),
            session_id=str(session_id) if session_id else None,
            session_seq=metadata.get("session_seq"),
            queue_depth=metadata.get("queue_depth"),
            sku_zone=metadata.get("sku_zone"),
            source_file=metadata.get("source_file"),
            frame_index=metadata.get("frame_index"),
        )
        record.set_metadata(metadata)
        return record

    def __repr__(self) -> str:
        return (
            "EventRecord("
            f"event_id={self.event_id!r}, store_id={self.store_id!r}, "
            f"visitor_id={self.visitor_id!r}, event_type={self.event_type!r}, "
            f"timestamp={self.timestamp!r})"
        )


class POSTransaction(Base):
    """
    POS transaction row used for conversion correlation.

    Challenge statement says POS records contain:
        store_id, transaction_id, timestamp, basket_value_inr

    There is no customer identity in POS data. Conversion is derived by checking
    visitors present in billing zone during the configured 5-minute window before
    transaction timestamp.
    """

    __tablename__ = "pos_transactions"
    __table_args__ = (
        UniqueConstraint("store_id", "transaction_id", name="uq_pos_store_transaction"),
        CheckConstraint("basket_value_inr >= 0", name="ck_pos_basket_value_non_negative"),
        Index("ix_pos_store_timestamp", "store_id", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    store_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    transaction_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    basket_value_inr: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    source_file: Mapped[str | None] = mapped_column(String(512), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "store_id": self.store_id,
            "transaction_id": self.transaction_id,
            "timestamp": self.timestamp.isoformat().replace("+00:00", "Z") if self.timestamp else None,
            "basket_value_inr": self.basket_value_inr,
            "source_file": self.source_file,
        }

    def __repr__(self) -> str:
        return (
            "POSTransaction("
            f"store_id={self.store_id!r}, transaction_id={self.transaction_id!r}, "
            f"timestamp={self.timestamp!r}, basket_value_inr={self.basket_value_inr!r})"
        )


class IngestionBatch(Base):
    """
    Audit table for event ingestion requests.

    This helps demonstrate production readiness and allows debugging of partial
    successes without relying only on stdout logs.

    Indexing note:
        trace_id is indexed through __table_args__ only. Do not also set
        mapped_column(index=True), otherwise SQLite can fail on startup because
        ix_ingestion_batches_trace_id is created twice.
    """

    __tablename__ = "ingestion_batches"
    __table_args__ = (
        Index("ix_ingestion_batches_created_at", "created_at"),
        Index("ix_ingestion_batches_trace_id", "trace_id"),
        Index("ix_ingestion_batches_status", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    batch_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, default=new_uuid)

    # IMPORTANT: no index=True here. The explicit Index above owns this index.
    trace_id: Mapped[str | None] = mapped_column(String(64), nullable=True)

    status: Mapped[str] = mapped_column(String(32), nullable=False, default=IngestionStatus.SUCCESS.value)

    requested_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    accepted_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rejected_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duplicate_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    store_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    errors_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")

    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)

    def set_store_ids(self, store_ids: list[str]) -> None:
        self.store_ids_json = _json_dumps(sorted(set(store_ids)))

    def store_ids(self) -> list[str]:
        loaded = _json_loads(self.store_ids_json)
        return loaded if isinstance(loaded, list) else []

    def set_errors(self, errors: list[dict[str, Any]]) -> None:
        self.errors_json = _json_dumps(errors)

    def errors(self) -> list[dict[str, Any]]:
        loaded = _json_loads(self.errors_json)
        return loaded if isinstance(loaded, list) else []

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "trace_id": self.trace_id,
            "status": self.status,
            "requested_count": self.requested_count,
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "duplicate_count": self.duplicate_count,
            "store_ids": self.store_ids(),
            "errors": self.errors(),
            "latency_ms": self.latency_ms,
            "created_at": self.created_at.isoformat().replace("+00:00", "Z") if self.created_at else None,
        }


class StoreHealthSnapshot(Base):
    """
    Optional cached store health snapshot.

    The health endpoint can compute from events directly. This table is included
    to support future streaming/pipeline writes and to keep the design extensible
    for multi-store deployments.
    """

    __tablename__ = "store_health_snapshots"
    __table_args__ = (
        UniqueConstraint("store_id", name="uq_store_health_store_id"),
        Index("ix_store_health_last_event_timestamp", "last_event_timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # Unique constraint is defined in __table_args__ for a named constraint.
    store_id: Mapped[str] = mapped_column(String(64), nullable=False)

    last_event_timestamp: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_event_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    total_events_seen: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="UNKNOWN")
    warnings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )

    def set_warnings(self, warnings: list[str]) -> None:
        self.warnings_json = _json_dumps(warnings)

    def warnings(self) -> list[str]:
        loaded = _json_loads(self.warnings_json)
        return loaded if isinstance(loaded, list) else []

    def to_dict(self) -> dict[str, Any]:
        return {
            "store_id": self.store_id,
            "last_event_timestamp": (
                self.last_event_timestamp.isoformat().replace("+00:00", "Z")
                if self.last_event_timestamp
                else None
            ),
            "last_event_id": self.last_event_id,
            "total_events_seen": self.total_events_seen,
            "status": self.status,
            "warnings": self.warnings(),
            "updated_at": self.updated_at.isoformat().replace("+00:00", "Z") if self.updated_at else None,
        }


class AnomalyRecord(Base):
    """
    Persisted anomaly record.

    The /anomalies endpoint can compute active anomalies on demand and optionally
    persist them for audit/demo. This model supports severity, triggering event
    IDs, and resolution lifecycle.
    """

    __tablename__ = "anomalies"
    __table_args__ = (
        Index("ix_anomalies_store_active", "store_id", "is_active"),
        Index("ix_anomalies_store_type", "store_id", "anomaly_type"),
        Index("ix_anomalies_detected_at", "detected_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    anomaly_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, default=new_uuid)
    store_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    anomaly_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, default=AnomalySeverity.INFO.value)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    triggering_event_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    metric_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    threshold_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, index=True)
    detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def set_triggering_event_ids(self, event_ids: list[str]) -> None:
        self.triggering_event_ids_json = _json_dumps(event_ids)

    def triggering_event_ids(self) -> list[str]:
        loaded = _json_loads(self.triggering_event_ids_json)
        return loaded if isinstance(loaded, list) else []

    def to_dict(self) -> dict[str, Any]:
        return {
            "anomaly_id": self.anomaly_id,
            "store_id": self.store_id,
            "type": self.anomaly_type,
            "severity": self.severity,
            "message": self.message,
            "triggering_event_ids": self.triggering_event_ids(),
            "metric_value": self.metric_value,
            "threshold_value": self.threshold_value,
            "is_active": self.is_active,
            "detected_at": self.detected_at.isoformat().replace("+00:00", "Z") if self.detected_at else None,
            "resolved_at": self.resolved_at.isoformat().replace("+00:00", "Z") if self.resolved_at else None,
        }


# -----------------------------------------------------------------------------
# Lightweight aggregate helpers used by services/tests
# -----------------------------------------------------------------------------

def event_type_case_expression() -> Any:
    """
    Small helper kept for future query extensions.

    Importing func here avoids every service importing SQLAlchemy internals for
    simple aggregate timestamps.
    """
    return func.count(EventRecord.id)