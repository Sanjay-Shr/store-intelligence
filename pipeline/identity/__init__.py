"""
Production identity package for Store Intelligence.

This package contains the production-grade identity layer used to prevent
incorrect visitor counts in real stores. It is designed around conservative,
auditable decision making:

- stable track lifecycle validation before events are emitted,
- line-crossing based ENTRY / EXIT,
- cross-camera topology and re-identification scoring,
- global visitor/session registry,
- staff/customer classification,
- production event building,
- strict quality gating before API ingestion.

Important production note:
    This package does not by itself include a heavy person detector model. A
    detector adapter should feed DetectionCandidate objects into
    ProductionIdentityPipeline. This keeps the identity layer model-agnostic and
    allows YOLO, RT-DETR, managed CV services, or another approved detector to be
    plugged in without changing downstream APIs.
"""

from pipeline.identity.camera_topology import (
    CameraEdge,
    CameraNode,
    CameraTopology,
    HandoffDecision,
    HandoffWindow,
    TopologyRegistry,
    build_default_topology_from_cameras,
    infer_camera_role_from_text,
)
from pipeline.identity.config import (
    AuditConfig,
    BillingQueueConfig,
    CameraPolicy,
    CrossCameraConfig,
    DetectorQualityConfig,
    EventQualityConfig,
    GroupHandlingConfig,
    IdentityRuntimeMode,
    LineCrossingConfig,
    ProductionIdentityConfig,
    ReIdConfig,
    StaffClassificationConfig,
    TrackLifecycleConfig,
    UnknownIdentityPolicy,
    ZoneDwellConfig,
    load_identity_config_from_env,
)
from pipeline.identity.event_builder import (
    BuildContext,
    EventBuildResult,
    LineDefinition,
    ProductionEventBuilder,
    TrackEventState,
    TrackZoneState,
    ZoneDefinition,
)
from pipeline.identity.geometry import (
    BoundingBox,
    LineCrossingDirection,
    LineSegment,
    Point,
    Polygon,
    Size,
    TrajectoryPoint,
    average_confidence,
    average_point,
    bbox_from_raw,
    bbox_from_xywh,
    bottom_center_distance,
    boxes_are_near_duplicates,
    centroid_distance,
    crossed_line,
    crossing_direction,
    displacement,
    is_stable_trajectory,
    movement_straightness,
    non_max_suppression,
    points_from_raw,
    trajectory_distance,
)
from pipeline.identity.production_identity_pipeline import (
    FrameIdentityInput,
    FrameIdentityResult,
    ProductionIdentityPipeline,
    ProductionPipelineSnapshot,
)
from pipeline.identity.quality_gate import (
    EventQualityGate,
    QualityGateResult,
)
from pipeline.identity.reid import (
    ReIdMatcher,
    ReIdScore,
    ReIdSignature,
    cosine_similarity,
    histogram_intersection_similarity,
    numeric_similarity,
    time_decay_score,
    update_embedding_ema,
)
from pipeline.identity.session_registry import (
    RegistrySnapshot,
    SessionAssignment,
    SessionRegistry,
)
from pipeline.identity.staff_classifier import (
    StaffClassifier,
    StaffEvidence,
    StaffFeatureSummary,
)
from pipeline.identity.track_lifecycle import (
    AssociationDecision,
    TrackLifecycleManager,
    TrackUpdateResult,
)
from pipeline.identity.types import (
    CameraDescriptor,
    CameraRole,
    DetectionCandidate,
    DetectionSource,
    EventEvidence,
    EventQualityDecision,
    EventQualityStatus,
    IdentityCandidate,
    IdentityLinkDecision,
    IdentityLinkResult,
    IdentitySession,
    ProductionEventType,
    ProductionIdentityAuditRecord,
    RejectionReason,
    StaffClassification,
    StaffDecision,
    TrackLifecycleStatus,
    TrackObservation,
    TrackState,
    TrackValidationDecision,
    iso_z,
    metadata_copy,
    parse_datetime,
    safe_float,
    safe_int,
    utc_now,
)

__all__ = [
    # geometry
    "Point",
    "Size",
    "BoundingBox",
    "LineSegment",
    "LineCrossingDirection",
    "Polygon",
    "TrajectoryPoint",
    "crossing_direction",
    "crossed_line",
    "average_point",
    "trajectory_distance",
    "displacement",
    "movement_straightness",
    "average_confidence",
    "is_stable_trajectory",
    "centroid_distance",
    "bottom_center_distance",
    "boxes_are_near_duplicates",
    "non_max_suppression",
    "points_from_raw",
    "bbox_from_xywh",
    "bbox_from_raw",
    # types
    "CameraRole",
    "DetectionSource",
    "TrackLifecycleStatus",
    "RejectionReason",
    "IdentityLinkDecision",
    "StaffDecision",
    "EventQualityStatus",
    "ProductionEventType",
    "CameraDescriptor",
    "DetectionCandidate",
    "TrackObservation",
    "TrackState",
    "TrackValidationDecision",
    "StaffClassification",
    "IdentityCandidate",
    "IdentityLinkResult",
    "IdentitySession",
    "EventEvidence",
    "EventQualityDecision",
    "ProductionIdentityAuditRecord",
    "utc_now",
    "iso_z",
    "parse_datetime",
    "safe_float",
    "safe_int",
    "metadata_copy",
    # config
    "IdentityRuntimeMode",
    "UnknownIdentityPolicy",
    "DetectorQualityConfig",
    "TrackLifecycleConfig",
    "LineCrossingConfig",
    "ZoneDwellConfig",
    "BillingQueueConfig",
    "CrossCameraConfig",
    "ReIdConfig",
    "StaffClassificationConfig",
    "GroupHandlingConfig",
    "EventQualityConfig",
    "AuditConfig",
    "CameraPolicy",
    "ProductionIdentityConfig",
    "load_identity_config_from_env",
    # topology
    "HandoffWindow",
    "CameraNode",
    "CameraEdge",
    "HandoffDecision",
    "CameraTopology",
    "TopologyRegistry",
    "infer_camera_role_from_text",
    "build_default_topology_from_cameras",
    # lifecycle
    "AssociationDecision",
    "TrackUpdateResult",
    "TrackLifecycleManager",
    # reid
    "ReIdSignature",
    "ReIdScore",
    "ReIdMatcher",
    "cosine_similarity",
    "histogram_intersection_similarity",
    "numeric_similarity",
    "time_decay_score",
    "update_embedding_ema",
    # sessions
    "SessionAssignment",
    "RegistrySnapshot",
    "SessionRegistry",
    # staff
    "StaffEvidence",
    "StaffFeatureSummary",
    "StaffClassifier",
    # event builder
    "ZoneDefinition",
    "LineDefinition",
    "TrackZoneState",
    "TrackEventState",
    "BuildContext",
    "EventBuildResult",
    "ProductionEventBuilder",
    # quality gate
    "QualityGateResult",
    "EventQualityGate",
    # orchestrator
    "FrameIdentityInput",
    "FrameIdentityResult",
    "ProductionPipelineSnapshot",
    "ProductionIdentityPipeline",
]
