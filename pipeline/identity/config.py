"""
Production identity configuration for Store Intelligence.

This module centralizes thresholds and policy switches for the production-grade
identity layer. The purpose is to prevent unsafe hard-coded counting logic from
being scattered across detector, tracker, staff classifier, session registry,
and event builder modules.

Production principles:
    - Do not count a visitor from a single noisy frame.
    - Do not emit ENTRY/EXIT without line-crossing evidence.
    - Do not merge identities when the match is ambiguous.
    - Do not collapse real group members into one visitor.
    - Do not mark staff unless evidence is strong and auditable.
    - Do not silently use low-confidence events for business metrics.

The defaults are conservative. A deployment can tune these thresholds per store,
camera, and lighting condition after calibration and validation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from pipeline.identity.types import CameraRole


class IdentityRuntimeMode(str, Enum):
    """Runtime mode for production identity pipeline."""

    STRICT = "STRICT"
    BALANCED = "BALANCED"
    DIAGNOSTIC = "DIAGNOSTIC"


class UnknownIdentityPolicy(str, Enum):
    """How to handle journey tracks that cannot be linked to an entry anchor."""

    DROP_FROM_CUSTOMER_METRICS = "DROP_FROM_CUSTOMER_METRICS"
    KEEP_AS_LOW_CONFIDENCE = "KEEP_AS_LOW_CONFIDENCE"
    CREATE_NEW_VISITOR = "CREATE_NEW_VISITOR"


@dataclass(frozen=True, slots=True)
class DetectorQualityConfig:
    """Detection candidate quality gates."""

    min_person_confidence: float = 0.45
    min_person_area: float = 120.0
    max_person_area_ratio: float = 0.75
    min_person_height: float = 12.0
    min_person_width: float = 6.0
    min_person_aspect_ratio: float = 0.15
    max_person_aspect_ratio: float = 2.5
    nms_iou_threshold: float = 0.6
    duplicate_iou_threshold: float = 0.72
    duplicate_centroid_distance_px: float = 10.0
    allow_motion_fallback: bool = True
    motion_fallback_max_business_confidence: float = 0.55


@dataclass(frozen=True, slots=True)
class TrackLifecycleConfig:
    """Single-camera track lifecycle thresholds."""

    min_confirmed_frames: int = 5
    min_confirmed_duration_seconds: float = 0.35
    min_average_confidence: float = 0.45
    max_missing_frames: int = 12
    max_frame_gap: int = 8
    min_total_motion_px: float = 3.0
    min_entry_exit_motion_px: float = 8.0
    track_ttl_seconds: float = 15.0
    duplicate_track_iou_threshold: float = 0.78
    duplicate_track_min_overlap_ratio: float = 0.88
    preserve_group_tracks_min_centroid_distance_px: float = 18.0


@dataclass(frozen=True, slots=True)
class LineCrossingConfig:
    """Line-crossing rules for ENTRY and EXIT."""

    min_crossing_motion_px: float = 8.0
    side_tolerance_px: float = 1.5
    require_confirmed_track: bool = True
    require_direction_match: bool = True
    allow_touching_as_warning: bool = False
    entry_event_cooldown_seconds: float = 30.0
    exit_event_cooldown_seconds: float = 15.0
    reentry_min_gap_seconds: float = 20.0
    reentry_max_gap_seconds: float = 1800.0


@dataclass(frozen=True, slots=True)
class ZoneDwellConfig:
    """Zone occupancy and dwell thresholds."""

    min_zone_enter_confidence: float = 0.45
    min_zone_exit_confidence: float = 0.4
    min_dwell_seconds: float = 30.0
    dwell_update_interval_seconds: float = 30.0
    min_zone_presence_frames: int = 4
    zone_exit_grace_seconds: float = 5.0
    use_foot_point_for_zone: bool = True


@dataclass(frozen=True, slots=True)
class BillingQueueConfig:
    """Billing queue event rules."""

    min_queue_presence_seconds: float = 8.0
    min_queue_depth_for_join: int = 1
    abandon_min_wait_seconds: float = 20.0
    abandon_without_purchase_seconds: float = 120.0
    max_queue_depth_reasonable: int = 50
    billing_zone_names: tuple[str, ...] = ("BILLING", "CHECKOUT", "COUNTER", "POS")


@dataclass(frozen=True, slots=True)
class CrossCameraConfig:
    """Cross-camera identity handoff rules."""

    enabled: bool = True
    max_handoff_seconds: float = 300.0
    min_same_visitor_score: float = 0.72
    min_embedding_similarity: float = 0.62
    strong_embedding_similarity: float = 0.78
    max_ambiguous_candidate_gap: float = 0.08
    allow_geometry_only_linking: bool = True
    geometry_only_max_handoff_seconds: float = 90.0
    require_topology_match: bool = True
    unknown_identity_policy: UnknownIdentityPolicy = UnknownIdentityPolicy.DROP_FROM_CUSTOMER_METRICS
    never_merge_two_entry_anchors: bool = True
    preserve_group_members: bool = True
    max_active_sessions_per_store: int = 5000


@dataclass(frozen=True, slots=True)
class ReIdConfig:
    """Appearance embedding and fallback signature rules."""

    enabled: bool = True
    embedding_dimension: int | None = None
    min_crop_height_px: int = 32
    min_crop_width_px: int = 16
    embedding_ttl_seconds: float = 1800.0
    update_embedding_with_ema: bool = True
    embedding_ema_alpha: float = 0.35
    fallback_signature_enabled: bool = True
    fallback_color_histogram_bins: int = 16
    fallback_signature_weight: float = 0.25


@dataclass(frozen=True, slots=True)
class StaffClassificationConfig:
    """Staff/customer classification rules."""

    enabled: bool = True
    mark_staff_only_when_high_confidence: bool = True
    staff_score_threshold: float = 0.78
    possible_staff_score_threshold: float = 0.58
    min_independent_evidence_count: int = 2
    min_staff_zone_dwell_seconds: float = 90.0
    min_counter_dwell_seconds: float = 60.0
    min_repeated_service_interactions: int = 3
    long_presence_without_entry_seconds: float = 180.0
    staff_only_zone_names: tuple[str, ...] = ("STAFF", "BACK_OFFICE", "EMPLOYEE", "COUNTER_STAFF")
    counter_zone_names: tuple[str, ...] = ("BILLING", "CHECKOUT", "COUNTER", "POS")
    uniform_classifier_enabled: bool = False
    uniform_classifier_min_confidence: float = 0.82
    exclude_possible_staff_from_customer_metrics: bool = False


@dataclass(frozen=True, slots=True)
class GroupHandlingConfig:
    """Group entry and group-safe counting rules."""

    enabled: bool = True
    group_entry_window_seconds: float = 3.0
    min_group_size: int = 2
    high_confidence_max_group_size: int = 6
    medium_confidence_max_group_size: int = 10
    large_burst_low_confidence_threshold: int = 11
    require_distinct_tracks: bool = True
    min_centroid_distance_px: float = 16.0
    max_pairwise_iou_for_distinct_people: float = 0.65
    never_collapse_group_members: bool = True
    annotate_large_bursts_as_diagnostic: bool = True


@dataclass(frozen=True, slots=True)
class EventQualityConfig:
    """Final event emission quality gates."""

    min_event_confidence: float = 0.45
    min_business_metric_confidence: float = 0.55
    fail_on_missing_store_id: bool = True
    fail_on_missing_camera_id: bool = True
    fail_on_missing_visitor_id: bool = True
    fail_on_missing_session_id: bool = True
    require_evidence_metadata: bool = True
    allow_low_confidence_diagnostics: bool = True
    diagnostics_do_not_affect_metrics: bool = True
    max_metadata_bytes: int = 8192


@dataclass(frozen=True, slots=True)
class AuditConfig:
    """Audit and report configuration."""

    enabled: bool = True
    include_rejected_candidates: bool = True
    include_quality_gate_failures: bool = True
    include_identity_ambiguity: bool = True
    include_staff_candidates: bool = True
    include_group_clusters: bool = True
    max_audit_records_per_run: int = 250000


@dataclass(frozen=True, slots=True)
class CameraPolicy:
    """Per-camera production policy."""

    camera_id: str
    role: CameraRole = CameraRole.UNKNOWN
    can_emit_entry: bool = False
    can_emit_exit: bool = False
    can_emit_zone_events: bool = False
    can_emit_billing_events: bool = False
    can_classify_staff: bool = True
    trackable: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_role(camera_id: str, role: CameraRole, metadata: Mapping[str, Any] | None = None) -> "CameraPolicy":
        if role == CameraRole.ENTRY:
            return CameraPolicy(
                camera_id=camera_id,
                role=role,
                can_emit_entry=True,
                can_emit_exit=True,
                can_emit_zone_events=False,
                can_emit_billing_events=False,
                metadata=dict(metadata or {}),
            )
        if role == CameraRole.EXIT:
            return CameraPolicy(
                camera_id=camera_id,
                role=role,
                can_emit_entry=False,
                can_emit_exit=True,
                can_emit_zone_events=False,
                can_emit_billing_events=False,
                metadata=dict(metadata or {}),
            )
        if role in {CameraRole.FLOOR, CameraRole.ZONE}:
            return CameraPolicy(
                camera_id=camera_id,
                role=role,
                can_emit_zone_events=True,
                metadata=dict(metadata or {}),
            )
        if role == CameraRole.BILLING:
            return CameraPolicy(
                camera_id=camera_id,
                role=role,
                can_emit_zone_events=True,
                can_emit_billing_events=True,
                metadata=dict(metadata or {}),
            )
        return CameraPolicy(camera_id=camera_id, role=role, metadata=dict(metadata or {}))


@dataclass(frozen=True, slots=True)
class ProductionIdentityConfig:
    """Top-level production identity configuration."""

    runtime_mode: IdentityRuntimeMode = IdentityRuntimeMode.BALANCED
    detector: DetectorQualityConfig = field(default_factory=DetectorQualityConfig)
    track_lifecycle: TrackLifecycleConfig = field(default_factory=TrackLifecycleConfig)
    line_crossing: LineCrossingConfig = field(default_factory=LineCrossingConfig)
    zone_dwell: ZoneDwellConfig = field(default_factory=ZoneDwellConfig)
    billing_queue: BillingQueueConfig = field(default_factory=BillingQueueConfig)
    cross_camera: CrossCameraConfig = field(default_factory=CrossCameraConfig)
    reid: ReIdConfig = field(default_factory=ReIdConfig)
    staff: StaffClassificationConfig = field(default_factory=StaffClassificationConfig)
    group: GroupHandlingConfig = field(default_factory=GroupHandlingConfig)
    event_quality: EventQualityConfig = field(default_factory=EventQualityConfig)
    audit: AuditConfig = field(default_factory=AuditConfig)
    camera_policies: dict[str, CameraPolicy] = field(default_factory=dict)

    def policy_for_camera(self, camera_id: str, fallback_role: CameraRole = CameraRole.UNKNOWN) -> CameraPolicy:
        policy = self.camera_policies.get(camera_id)
        if policy:
            return policy
        return CameraPolicy.from_role(camera_id, fallback_role)

    def strict_copy(self) -> "ProductionIdentityConfig":
        """Return stricter settings for high-precision production validation."""
        return ProductionIdentityConfig(
            runtime_mode=IdentityRuntimeMode.STRICT,
            detector=DetectorQualityConfig(
                min_person_confidence=max(0.6, self.detector.min_person_confidence),
                min_person_area=self.detector.min_person_area,
                max_person_area_ratio=self.detector.max_person_area_ratio,
                min_person_height=self.detector.min_person_height,
                min_person_width=self.detector.min_person_width,
                min_person_aspect_ratio=self.detector.min_person_aspect_ratio,
                max_person_aspect_ratio=self.detector.max_person_aspect_ratio,
                nms_iou_threshold=self.detector.nms_iou_threshold,
                duplicate_iou_threshold=self.detector.duplicate_iou_threshold,
                duplicate_centroid_distance_px=self.detector.duplicate_centroid_distance_px,
                allow_motion_fallback=False,
                motion_fallback_max_business_confidence=self.detector.motion_fallback_max_business_confidence,
            ),
            track_lifecycle=TrackLifecycleConfig(
                min_confirmed_frames=max(8, self.track_lifecycle.min_confirmed_frames),
                min_confirmed_duration_seconds=max(0.75, self.track_lifecycle.min_confirmed_duration_seconds),
                min_average_confidence=max(0.6, self.track_lifecycle.min_average_confidence),
                max_missing_frames=self.track_lifecycle.max_missing_frames,
                max_frame_gap=self.track_lifecycle.max_frame_gap,
                min_total_motion_px=max(5.0, self.track_lifecycle.min_total_motion_px),
                min_entry_exit_motion_px=max(12.0, self.track_lifecycle.min_entry_exit_motion_px),
                track_ttl_seconds=self.track_lifecycle.track_ttl_seconds,
                duplicate_track_iou_threshold=self.track_lifecycle.duplicate_track_iou_threshold,
                duplicate_track_min_overlap_ratio=self.track_lifecycle.duplicate_track_min_overlap_ratio,
                preserve_group_tracks_min_centroid_distance_px=self.track_lifecycle.preserve_group_tracks_min_centroid_distance_px,
            ),
            line_crossing=self.line_crossing,
            zone_dwell=self.zone_dwell,
            billing_queue=self.billing_queue,
            cross_camera=self.cross_camera,
            reid=self.reid,
            staff=self.staff,
            group=self.group,
            event_quality=EventQualityConfig(
                min_event_confidence=max(0.6, self.event_quality.min_event_confidence),
                min_business_metric_confidence=max(0.7, self.event_quality.min_business_metric_confidence),
                fail_on_missing_store_id=self.event_quality.fail_on_missing_store_id,
                fail_on_missing_camera_id=self.event_quality.fail_on_missing_camera_id,
                fail_on_missing_visitor_id=self.event_quality.fail_on_missing_visitor_id,
                fail_on_missing_session_id=self.event_quality.fail_on_missing_session_id,
                require_evidence_metadata=self.event_quality.require_evidence_metadata,
                allow_low_confidence_diagnostics=self.event_quality.allow_low_confidence_diagnostics,
                diagnostics_do_not_affect_metrics=self.event_quality.diagnostics_do_not_affect_metrics,
                max_metadata_bytes=self.event_quality.max_metadata_bytes,
            ),
            audit=self.audit,
            camera_policies=self.camera_policies,
        )


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def load_identity_config_from_env() -> ProductionIdentityConfig:
    """
    Load production identity config from environment overrides.

    Only core high-impact thresholds are exposed here. Store/camera-specific
    policy should come from layout/topology files, not environment variables.
    """
    mode_text = os.getenv("STORE_IDENTITY_RUNTIME_MODE", IdentityRuntimeMode.BALANCED.value).upper()
    runtime_mode = IdentityRuntimeMode(mode_text) if mode_text in IdentityRuntimeMode._value2member_map_ else IdentityRuntimeMode.BALANCED

    config = ProductionIdentityConfig(
        runtime_mode=runtime_mode,
        detector=DetectorQualityConfig(
            min_person_confidence=_env_float("STORE_IDENTITY_MIN_PERSON_CONFIDENCE", 0.45),
            min_person_area=_env_float("STORE_IDENTITY_MIN_PERSON_AREA", 120.0),
            allow_motion_fallback=_env_bool("STORE_IDENTITY_ALLOW_MOTION_FALLBACK", True),
        ),
        track_lifecycle=TrackLifecycleConfig(
            min_confirmed_frames=_env_int("STORE_IDENTITY_MIN_CONFIRMED_FRAMES", 5),
            min_average_confidence=_env_float("STORE_IDENTITY_MIN_TRACK_CONFIDENCE", 0.45),
            max_missing_frames=_env_int("STORE_IDENTITY_MAX_MISSING_FRAMES", 12),
        ),
        cross_camera=CrossCameraConfig(
            enabled=_env_bool("STORE_IDENTITY_CROSS_CAMERA_ENABLED", True),
            max_handoff_seconds=_env_float("STORE_IDENTITY_MAX_HANDOFF_SECONDS", 300.0),
            min_same_visitor_score=_env_float("STORE_IDENTITY_MIN_SAME_VISITOR_SCORE", 0.72),
        ),
        staff=StaffClassificationConfig(
            enabled=_env_bool("STORE_IDENTITY_STAFF_CLASSIFIER_ENABLED", True),
            staff_score_threshold=_env_float("STORE_IDENTITY_STAFF_SCORE_THRESHOLD", 0.78),
            possible_staff_score_threshold=_env_float("STORE_IDENTITY_POSSIBLE_STAFF_SCORE_THRESHOLD", 0.58),
        ),
        event_quality=EventQualityConfig(
            min_event_confidence=_env_float("STORE_IDENTITY_MIN_EVENT_CONFIDENCE", 0.45),
            min_business_metric_confidence=_env_float("STORE_IDENTITY_MIN_BUSINESS_CONFIDENCE", 0.55),
        ),
    )

    if runtime_mode == IdentityRuntimeMode.STRICT:
        return config.strict_copy()
    return config
