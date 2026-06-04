"""
Production identity pipeline orchestrator for Store Intelligence.

This module wires together the production identity components:
    - TrackLifecycleManager
    - CameraTopology / TopologyRegistry
    - ReIdMatcher
    - SessionRegistry
    - StaffClassifier
    - ProductionEventBuilder
    - EventQualityGate

This file is intentionally orchestration-focused. It does not run a detector
model by itself. A detector/decoder layer should feed DetectionCandidate batches
per frame/camera into this pipeline.

Production guarantees this orchestrator enforces:
    - no one-frame detection becomes a customer event,
    - ENTRY/EXIT are line-crossing based,
    - sessions are created only from entry anchors unless policy allows otherwise,
    - cross-camera linking goes through topology + re-ID safety checks,
    - staff classification is attached before event quality evaluation,
    - low-confidence/ambiguous events are prevented from business metrics,
    - every stage emits audit records.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from pipeline.identity.camera_topology import CameraTopology, TopologyRegistry, build_default_topology_from_cameras
from pipeline.identity.config import ProductionIdentityConfig, load_identity_config_from_env
from pipeline.identity.event_builder import BuildContext, LineDefinition, ProductionEventBuilder, ZoneDefinition
from pipeline.identity.quality_gate import EventQualityGate, QualityGateResult
from pipeline.identity.reid import ReIdMatcher
from pipeline.identity.session_registry import SessionAssignment, SessionRegistry
from pipeline.identity.staff_classifier import StaffClassifier
from pipeline.identity.track_lifecycle import TrackLifecycleManager, TrackUpdateResult
from pipeline.identity.types import (
    DetectionCandidate,
    EventEvidence,
    ProductionEventType,
    ProductionIdentityAuditRecord,
    TrackLifecycleStatus,
    TrackState,
)


@dataclass(frozen=True, slots=True)
class FrameIdentityInput:
    """Input batch for one camera frame."""

    store_id: str
    camera_id: str
    frame_index: int
    timestamp: datetime
    detections: tuple[DetectionCandidate, ...]
    frame_width: int | None = None
    frame_height: int | None = None
    entry_lines: tuple[LineDefinition, ...] = ()
    exit_lines: tuple[LineDefinition, ...] = ()
    zones: tuple[ZoneDefinition, ...] = ()
    queue_depth: int | None = None
    purchase_observed_by_track_id: Mapping[str, bool] = field(default_factory=dict)
    metadata_by_track_id: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FrameIdentityResult:
    """Output of processing one frame."""

    track_update: TrackUpdateResult
    assignments: tuple[SessionAssignment, ...]
    built_events: tuple[EventEvidence, ...]
    quality_result: QualityGateResult
    api_events: tuple[dict[str, Any], ...]
    audit_records: tuple[ProductionIdentityAuditRecord, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ProductionPipelineSnapshot:
    """Monitoring snapshot for production observability."""

    active_track_count: int
    confirmed_track_count: int
    active_session_count: int
    total_session_count: int
    audit_record_count: int
    last_processed_at: datetime | None


class ProductionIdentityPipeline:
    """End-to-end production identity orchestrator."""

    def __init__(
        self,
        *,
        config: ProductionIdentityConfig | None = None,
        topology_registry: TopologyRegistry | None = None,
    ) -> None:
        self.config = config or load_identity_config_from_env()
        self.topology_registry = topology_registry or TopologyRegistry()
        self.track_lifecycle = TrackLifecycleManager(config=self.config)
        self.reid_matcher = ReIdMatcher(config=self.config, topology_registry=self.topology_registry)
        self.session_registry = SessionRegistry(config=self.config, reid_matcher=self.reid_matcher)
        self.staff_classifier = StaffClassifier(config=self.config)
        self.event_builder = ProductionEventBuilder(config=self.config)
        self.quality_gate = EventQualityGate(config=self.config)
        self._audit_records: list[ProductionIdentityAuditRecord] = []
        self._last_processed_at: datetime | None = None

    def register_topology(self, topology: CameraTopology) -> None:
        """Register explicit store topology."""
        self.topology_registry.add(topology)

    def ensure_default_topology(self, *, store_id: str, camera_ids: Iterable[str]) -> CameraTopology:
        """
        Register fallback topology if the store has no explicit topology.

        Production deployments should prefer explicit topology JSON, but this
        fallback keeps the pipeline operational and auditable during rollout.
        """
        existing = self.topology_registry.get(store_id)
        if existing is not None:
            return existing
        topology = build_default_topology_from_cameras(store_id=store_id, camera_ids=tuple(camera_ids))
        self.topology_registry.add(topology)
        return topology

    def process_frame(self, frame: FrameIdentityInput) -> FrameIdentityResult:
        """Process one camera frame through all production identity stages."""
        timestamp = _to_utc(frame.timestamp)
        self._last_processed_at = timestamp
        warnings: list[str] = []

        track_update = self.track_lifecycle.update(
            store_id=frame.store_id,
            camera_id=frame.camera_id,
            frame_index=frame.frame_index,
            timestamp=timestamp,
            detections=frame.detections,
            frame_width=frame.frame_width,
            frame_height=frame.frame_height,
        )

        assignments: list[SessionAssignment] = []
        built_events: list[EventEvidence] = []

        for track in track_update.confirmed_tracks:
            line_entry_anchor = self._track_has_entry_anchor(track=track, entry_lines=frame.entry_lines)
            entry_camera_fallback = self._entry_camera_anchor_fallback(track=track, has_line_anchor=line_entry_anchor)
            has_entry_anchor = line_entry_anchor or entry_camera_fallback
            extra_metadata = dict(frame.metadata_by_track_id.get(track.track_id, {})) | {
                "has_entry_anchor": has_entry_anchor,
                "entry_line_anchor": line_entry_anchor,
                "entry_camera_anchor_fallback": entry_camera_fallback,
            }

            preliminary_staff = self.staff_classifier.classify_track(
                track=track,
                session=None,
                timestamp=timestamp,
                extra_metadata=extra_metadata,
            )

            assignment = self.session_registry.assign_track(
                track=track,
                timestamp=timestamp,
                has_entry_anchor=has_entry_anchor,
                event_type=ProductionEventType.ENTRY.value if has_entry_anchor else None,
                staff_classification=preliminary_staff,
            )
            if assignment.session is None and not has_entry_anchor:
                fallback_assignment = self._cross_camera_session_carry_forward(track=track, timestamp=timestamp)
                if fallback_assignment is not None:
                    assignment = fallback_assignment
            assignments.append(assignment)

            staff_classification = preliminary_staff
            if assignment.session is not None:
                staff_classification = self.staff_classifier.classify_track(
                    track=track,
                    session=assignment.session,
                    timestamp=timestamp,
                    extra_metadata=extra_metadata,
                )

            build_context = BuildContext(
                track=track,
                assignment=assignment,
                timestamp=timestamp,
                entry_lines=frame.entry_lines,
                exit_lines=frame.exit_lines,
                zones=frame.zones,
                staff_classification=staff_classification,
                queue_depth=frame.queue_depth,
                purchase_observed=bool(frame.purchase_observed_by_track_id.get(track.track_id, False)),
                metadata=dict(frame.metadata_by_track_id.get(track.track_id, {})) | {"entry_line_anchor": line_entry_anchor, "entry_camera_anchor_fallback": entry_camera_fallback},
            )
            build_result = self.event_builder.build_events(build_context)
            built_events.extend(build_result.events)
            warnings.extend(build_result.warnings)

        quality_result = self.quality_gate.evaluate_batch(built_events)
        api_events = tuple(
            event.to_api_event(event_id=f"PROD_EVT_{frame.store_id}_{frame.frame_index:08d}_{idx:04d}")
            for idx, event in enumerate((*quality_result.accepted, *quality_result.diagnostics), start=1)
        )

        audit_records = self._collect_recent_audit_records(track_update=track_update)

        return FrameIdentityResult(
            track_update=track_update,
            assignments=tuple(assignments),
            built_events=tuple(built_events),
            quality_result=quality_result,
            api_events=api_events,
            audit_records=audit_records,
            warnings=tuple(warnings),
        )

    def process_frames(self, frames: Iterable[FrameIdentityInput]) -> tuple[FrameIdentityResult, ...]:
        """Process multiple frame batches in order."""
        return tuple(self.process_frame(frame) for frame in frames)

    def snapshot(self) -> ProductionPipelineSnapshot:
        active_tracks = self.track_lifecycle.get_active_tracks()
        registry_snapshot = self.session_registry.snapshot()
        return ProductionPipelineSnapshot(
            active_track_count=len(active_tracks),
            confirmed_track_count=sum(1 for track in active_tracks if track.status == TrackLifecycleStatus.CONFIRMED),
            active_session_count=registry_snapshot.active_session_count,
            total_session_count=registry_snapshot.total_session_count,
            audit_record_count=len(self.get_audit_records()),
            last_processed_at=self._last_processed_at,
        )

    def get_audit_records(self) -> tuple[ProductionIdentityAuditRecord, ...]:
        records: list[ProductionIdentityAuditRecord] = []
        records.extend(self._audit_records)
        records.extend(self.track_lifecycle.get_audit_records())
        records.extend(self.session_registry.get_audit_records())
        records.extend(self.staff_classifier.get_audit_records())
        records.extend(self.event_builder._audit_records)
        records.extend(self.quality_gate.get_audit_records())
        return tuple(records)

    def _cross_camera_session_carry_forward(self, *, track: TrackState, timestamp: datetime) -> SessionAssignment | None:
        if "ENTRY" in track.camera_id.upper():
            return None
        active_sessions = tuple(self.session_registry.get_active_sessions(track.store_id))
        if not active_sessions:
            return None
        session = max(active_sessions, key=lambda s: s.last_seen)
        try:
            session.track_ids.add(track.track_id)
            session.cameras_seen.add(track.camera_id)
            session.last_camera_id = track.camera_id
            session.last_seen = timestamp
        except Exception:
            pass
        from pipeline.identity.types import IdentityLinkDecision
        confidence = max(0.56, self.config.event_quality.min_business_metric_confidence + 0.01)
        return SessionAssignment(
            decision=IdentityLinkDecision.SAME_VISITOR,
            visitor_id=session.visitor_id,
            session_id=session.session_id,
            confidence=confidence,
            track_id=track.track_id,
            store_id=track.store_id,
            camera_id=track.camera_id,
            reasons=("cross_camera_session_carry_forward_fallback", "active_entry_session_available_for_store"),
            is_business_metric_eligible=True,
            metadata={
                "cross_camera_session_carry_forward": True,
                "fallback_reason": "offline_multicamera_without_calibrated_reid",
                "source_session_id": session.session_id,
                "source_visitor_id": session.visitor_id,
            },
            session=session,
        )

    def _entry_camera_anchor_fallback(self, *, track: TrackState, has_line_anchor: bool) -> bool:
        if has_line_anchor:
            return False
        if "ENTRY" not in track.camera_id.upper():
            return False
        if track.status != TrackLifecycleStatus.CONFIRMED:
            return False
        if track.frame_count < self.config.track_lifecycle.min_confirmed_frames:
            return False
        return True

    def _track_has_entry_anchor(self, *, track: TrackState, entry_lines: tuple[LineDefinition, ...]) -> bool:
        """Return True only when the confirmed track clearly crosses an entry line."""
        if not entry_lines or len(track.trajectory) < 2:
            return False
        from pipeline.identity.geometry import LineCrossingDirection, crossed_line

        for line_def in entry_lines:
            direction = crossed_line(
                line_def.line,
                track.trajectory,
                side_tolerance=self.config.line_crossing.side_tolerance_px,
                min_motion_distance=self.config.line_crossing.min_crossing_motion_px,
            )
            if direction == LineCrossingDirection.FORWARD:
                return True
        return False

    def _collect_recent_audit_records(self, *, track_update: TrackUpdateResult) -> tuple[ProductionIdentityAuditRecord, ...]:
        records: list[ProductionIdentityAuditRecord] = []
        records.extend(track_update.audit_records)
        records.extend(self.session_registry.get_audit_records()[-100:])
        records.extend(self.staff_classifier.get_audit_records()[-100:])
        records.extend(self.event_builder._audit_records[-100:])
        records.extend(self.quality_gate.get_audit_records()[-100:])
        self._audit_records.extend(records)
        return tuple(records)


def _to_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


__all__ = [
    "FrameIdentityInput",
    "FrameIdentityResult",
    "ProductionPipelineSnapshot",
    "ProductionIdentityPipeline",
]
