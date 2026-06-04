"""
Production identity domain types for Store Intelligence.

This module defines strongly typed objects used by the production identity layer.
The goal is to avoid loose dictionary handling in critical counting logic.

The identity layer is responsible for preventing bad production outcomes such as:
    - one real customer becoming many visitor IDs,
    - multiple real customers being collapsed into one visitor ID,
    - staff being counted as customers,
    - noisy motion blobs creating ENTRY events,
    - zone/billing camera tracks inflating unique visitor counts,
    - low-confidence detections silently affecting business metrics.

This module intentionally avoids importing FastAPI, SQLAlchemy, OpenCV, or model
SDKs. It is safe for tests, batch processing, and future streaming workers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping

from pipeline.identity.geometry import BoundingBox, Point, TrajectoryPoint


class CameraRole(str, Enum):
    """Supported camera roles in a retail store."""

    ENTRY = "ENTRY"
    EXIT = "EXIT"
    FLOOR = "FLOOR"
    ZONE = "ZONE"
    BILLING = "BILLING"
    BACK_OFFICE = "BACK_OFFICE"
    UNKNOWN = "UNKNOWN"


class DetectionSource(str, Enum):
    """Where a detection candidate came from."""

    PERSON_DETECTOR = "PERSON_DETECTOR"
    MOTION_FALLBACK = "MOTION_FALLBACK"
    MANUAL_LABEL = "MANUAL_LABEL"
    SYNTHETIC_TEST = "SYNTHETIC_TEST"
    UNKNOWN = "UNKNOWN"


class TrackLifecycleStatus(str, Enum):
    """Lifecycle state of a single-camera track."""

    CANDIDATE = "CANDIDATE"
    CONFIRMED = "CONFIRMED"
    LOST = "LOST"
    TERMINATED = "TERMINATED"
    REJECTED = "REJECTED"


class RejectionReason(str, Enum):
    """Reasons for rejecting a detection/track/event."""

    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    TOO_FEW_FRAMES = "TOO_FEW_FRAMES"
    INVALID_PERSON_BOX = "INVALID_PERSON_BOX"
    DUPLICATE_TRACK = "DUPLICATE_TRACK"
    OUTSIDE_TRACKABLE_AREA = "OUTSIDE_TRACKABLE_AREA"
    IN_IGNORED_ZONE = "IN_IGNORED_ZONE"
    AMBIGUOUS_IDENTITY = "AMBIGUOUS_IDENTITY"
    AMBIGUOUS_LINE_CROSSING = "AMBIGUOUS_LINE_CROSSING"
    NO_ENTRY_ANCHOR = "NO_ENTRY_ANCHOR"
    STAFF_EXCLUDED = "STAFF_EXCLUDED"
    QUALITY_GATE_FAILED = "QUALITY_GATE_FAILED"
    UNSUPPORTED_EVENT_TYPE = "UNSUPPORTED_EVENT_TYPE"


class IdentityLinkDecision(str, Enum):
    """Cross-camera identity decision."""

    SAME_VISITOR = "SAME_VISITOR"
    NEW_VISITOR = "NEW_VISITOR"
    AMBIGUOUS = "AMBIGUOUS"
    NO_CANDIDATE = "NO_CANDIDATE"
    REJECTED = "REJECTED"


class StaffDecision(str, Enum):
    """Staff/customer classification decision."""

    STAFF = "STAFF"
    CUSTOMER = "CUSTOMER"
    POSSIBLE_STAFF = "POSSIBLE_STAFF"
    UNKNOWN = "UNKNOWN"


class EventQualityStatus(str, Enum):
    """Quality gate status for event emission."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class ProductionEventType(str, Enum):
    """Production behavioural event types."""

    ENTRY = "ENTRY"
    EXIT = "EXIT"
    ZONE_ENTER = "ZONE_ENTER"
    ZONE_EXIT = "ZONE_EXIT"
    ZONE_DWELL = "ZONE_DWELL"
    BILLING_QUEUE_JOIN = "BILLING_QUEUE_JOIN"
    BILLING_QUEUE_ABANDON = "BILLING_QUEUE_ABANDON"
    REENTRY = "REENTRY"


def utc_now() -> datetime:
    """Timezone-aware UTC now."""
    return datetime.now(timezone.utc)


def iso_z(value: datetime) -> str:
    """Serialize datetime as UTC ISO string with Z suffix."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_datetime(value: str | datetime) -> datetime:
    """Parse datetime from ISO string or return normalized datetime."""
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        if "T" not in text and " " in text:
            text = text.replace(" ", "T", 1)
        dt = datetime.fromisoformat(text)

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def safe_float(value: Any, default: float = 0.0) -> float:
    """Best-effort float conversion."""
    try:
        return float(value)
    except Exception:
        return default


def safe_int(value: Any, default: int = 0) -> int:
    """Best-effort int conversion."""
    try:
        return int(value)
    except Exception:
        return default


@dataclass(frozen=True, slots=True)
class CameraDescriptor:
    """Configuration and identity for a camera stream."""

    store_id: str
    camera_id: str
    role: CameraRole = CameraRole.UNKNOWN
    source_file: str | None = None
    frame_width: int | None = None
    frame_height: int | None = None
    fps: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_entry_capable(self) -> bool:
        return self.role in {CameraRole.ENTRY, CameraRole.EXIT}

    def is_zone_capable(self) -> bool:
        return self.role in {CameraRole.FLOOR, CameraRole.ZONE, CameraRole.BILLING}

    def is_billing_capable(self) -> bool:
        return self.role == CameraRole.BILLING


@dataclass(frozen=True, slots=True)
class DetectionCandidate:
    """
    Single detection candidate before tracking.

    This should represent a likely person candidate. Production pipelines should
    prefer PERSON_DETECTOR candidates over MOTION_FALLBACK candidates.
    """

    detection_id: str
    store_id: str
    camera_id: str
    frame_index: int
    timestamp: datetime
    bbox: BoundingBox
    confidence: float
    source: DetectionSource = DetectionSource.UNKNOWN
    class_label: str = "person"
    embedding: tuple[float, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def centroid(self) -> Point:
        return self.bbox.centroid

    @property
    def foot_point(self) -> Point:
        return self.bbox.bottom_center

    def to_trajectory_point(self) -> TrajectoryPoint:
        return TrajectoryPoint(
            frame_index=self.frame_index,
            timestamp_seconds=self.timestamp.timestamp(),
            point=self.foot_point,
            bbox=self.bbox,
            confidence=self.confidence,
        )

    def is_person_like(self, *, min_area: float, max_area: float | None = None) -> bool:
        if self.class_label.lower() not in {"person", "customer", "staff", "employee"}:
            return False
        return self.bbox.is_reasonable_person_box(min_area=min_area, max_area=max_area)


@dataclass(slots=True)
class TrackObservation:
    """One observation attached to a track."""

    detection_id: str
    frame_index: int
    timestamp: datetime
    bbox: BoundingBox
    confidence: float
    camera_id: str
    embedding: tuple[float, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def trajectory_point(self) -> TrajectoryPoint:
        return TrajectoryPoint(
            frame_index=self.frame_index,
            timestamp_seconds=self.timestamp.timestamp(),
            point=self.bbox.bottom_center,
            bbox=self.bbox,
            confidence=self.confidence,
        )


@dataclass(slots=True)
class TrackState:
    """Single-camera track state."""

    track_id: str
    store_id: str
    camera_id: str
    status: TrackLifecycleStatus = TrackLifecycleStatus.CANDIDATE
    observations: list[TrackObservation] = field(default_factory=list)
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    rejected_reason: RejectionReason | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_observation(self, observation: TrackObservation) -> None:
        if observation.camera_id != self.camera_id:
            raise ValueError("observation camera_id does not match track camera_id")
        self.observations.append(observation)
        self.updated_at = observation.timestamp

    @property
    def first_observation(self) -> TrackObservation | None:
        return self.observations[0] if self.observations else None

    @property
    def last_observation(self) -> TrackObservation | None:
        return self.observations[-1] if self.observations else None

    @property
    def frame_count(self) -> int:
        return len(self.observations)

    @property
    def first_seen(self) -> datetime | None:
        obs = self.first_observation
        return obs.timestamp if obs else None

    @property
    def last_seen(self) -> datetime | None:
        obs = self.last_observation
        return obs.timestamp if obs else None

    @property
    def duration_seconds(self) -> float:
        if not self.first_seen or not self.last_seen:
            return 0.0
        return max(0.0, (self.last_seen - self.first_seen).total_seconds())

    @property
    def trajectory(self) -> list[TrajectoryPoint]:
        return [obs.trajectory_point for obs in self.observations]

    @property
    def average_confidence(self) -> float:
        values = [obs.confidence for obs in self.observations]
        return sum(values) / len(values) if values else 0.0

    @property
    def latest_bbox(self) -> BoundingBox | None:
        obs = self.last_observation
        return obs.bbox if obs else None


@dataclass(frozen=True, slots=True)
class TrackValidationDecision:
    """Decision produced by track lifecycle validation."""

    status: TrackLifecycleStatus
    accepted: bool
    confidence: float
    reasons: tuple[str, ...] = ()
    rejection_reason: RejectionReason | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StaffClassification:
    """Staff/customer classification result."""

    decision: StaffDecision
    confidence: float
    score: float
    reasons: tuple[str, ...] = ()
    features: dict[str, Any] = field(default_factory=dict)

    @property
    def is_staff(self) -> bool:
        return self.decision == StaffDecision.STAFF

    @property
    def is_customer(self) -> bool:
        return self.decision == StaffDecision.CUSTOMER


@dataclass(frozen=True, slots=True)
class IdentityCandidate:
    """Candidate match for cross-camera identity linking."""

    visitor_id: str
    session_id: str
    store_id: str
    last_seen: datetime
    last_camera_id: str
    score: float
    reasons: tuple[str, ...]
    embedding_similarity: float | None = None
    transition_seconds: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class IdentityLinkResult:
    """Cross-camera identity linking result."""

    decision: IdentityLinkDecision
    visitor_id: str | None
    session_id: str | None
    confidence: float
    score: float
    reasons: tuple[str, ...] = ()
    candidate: IdentityCandidate | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IdentitySession:
    """Global visitor/session identity across cameras."""

    visitor_id: str
    session_id: str
    store_id: str
    created_at: datetime
    last_seen: datetime
    first_camera_id: str
    last_camera_id: str
    track_ids: set[str] = field(default_factory=set)
    cameras_seen: set[str] = field(default_factory=set)
    event_types_seen: set[str] = field(default_factory=set)
    is_staff: bool = False
    staff_classification: StaffClassification | None = None
    embedding: tuple[float, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def update_from_track(
        self,
        *,
        track_id: str,
        camera_id: str,
        timestamp: datetime,
        event_type: str | None = None,
        embedding: tuple[float, ...] | None = None,
    ) -> None:
        self.track_ids.add(track_id)
        self.cameras_seen.add(camera_id)
        self.last_camera_id = camera_id
        self.last_seen = max(self.last_seen, timestamp)
        if event_type:
            self.event_types_seen.add(event_type)
        if embedding:
            self.embedding = embedding


@dataclass(frozen=True, slots=True)
class EventEvidence:
    """Evidence used to emit an API event."""

    track_id: str
    visitor_id: str
    session_id: str
    store_id: str
    camera_id: str
    event_type: ProductionEventType
    timestamp: datetime
    confidence: float
    bbox: BoundingBox | None = None
    zone_id: str | None = None
    line_id: str | None = None
    dwell_ms: int | None = None
    queue_depth: int | None = None
    is_staff: bool = False
    reasons: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_api_event(self, event_id: str) -> dict[str, Any]:
        """Convert evidence into API-compatible event dict."""
        meta = dict(self.metadata)
        meta.update(
            {
                "track_id": self.track_id,
                "session_id": self.session_id,
                "evidence_reasons": list(self.reasons),
                "production_identity_layer": True,
            }
        )
        if self.bbox:
            meta["bbox"] = [self.bbox.x1, self.bbox.y1, self.bbox.x2, self.bbox.y2]
        if self.line_id:
            meta["line_id"] = self.line_id
        if self.queue_depth is not None:
            meta["queue_depth"] = self.queue_depth

        return {
            "event_id": event_id,
            "store_id": self.store_id,
            "camera_id": self.camera_id,
            "visitor_id": self.visitor_id,
            "event_type": self.event_type.value,
            "timestamp": iso_z(self.timestamp),
            "zone_id": self.zone_id,
            "dwell_ms": self.dwell_ms,
            "is_staff": self.is_staff,
            "confidence": round(max(0.0, min(1.0, self.confidence)), 4),
            "metadata": meta,
        }


@dataclass(frozen=True, slots=True)
class EventQualityDecision:
    """Quality gate decision for an event candidate."""

    status: EventQualityStatus
    allowed: bool
    confidence: float
    reasons: tuple[str, ...] = ()
    rejection_reason: RejectionReason | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ProductionIdentityAuditRecord:
    """Audit record for identity decisions."""

    decision_type: str
    store_id: str
    camera_id: str | None
    track_id: str | None
    visitor_id: str | None
    session_id: str | None
    timestamp: datetime
    decision: str
    confidence: float
    reasons: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_type": self.decision_type,
            "store_id": self.store_id,
            "camera_id": self.camera_id,
            "track_id": self.track_id,
            "visitor_id": self.visitor_id,
            "session_id": self.session_id,
            "timestamp": iso_z(self.timestamp),
            "decision": self.decision,
            "confidence": self.confidence,
            "reasons": list(self.reasons),
            "metadata": self.metadata,
        }


def metadata_copy(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a mutable metadata dict."""
    return dict(value or {})
