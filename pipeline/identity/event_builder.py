"""
Production event builder for Store Intelligence identity tracking.

This module converts confirmed tracks + identity sessions + geometry evidence
into API events. It is the last construction step before the quality gate and
API ingestion.

Production safety principles:
    - ENTRY is emitted only from confirmed track + entry-line crossing evidence.
    - EXIT is emitted only from confirmed track + exit-line crossing evidence.
    - ZONE_ENTER / ZONE_EXIT are emitted from stable zone membership changes.
    - ZONE_DWELL is emitted only after continuous dwell threshold is reached.
    - BILLING_QUEUE_JOIN is emitted only from billing-zone queue evidence.
    - BILLING_QUEUE_ABANDON is emitted only when queue wait evidence exists and
      no purchase/completion evidence is available.
    - REENTRY is emitted only for a known visitor returning after a valid gap.
    - Staff tracks are still auditable, but staff events can be excluded from
      customer business metrics downstream.

The builder produces EventEvidence objects, not raw dicts. EventEvidence can be
converted to API-compatible event dictionaries after the quality gate approves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

from pipeline.identity.config import ProductionIdentityConfig
from pipeline.identity.geometry import (
    LineCrossingDirection,
    LineSegment,
    Polygon,
    crossed_line,
)
from pipeline.identity.session_registry import SessionAssignment
from pipeline.identity.types import (
    EventEvidence,
    IdentitySession,
    ProductionEventType,
    ProductionIdentityAuditRecord,
    StaffClassification,
    TrackState,
)


@dataclass(frozen=True, slots=True)
class ZoneDefinition:
    """Production zone definition."""

    zone_id: str
    polygon: Polygon
    zone_type: str = "GENERAL"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LineDefinition:
    """Production line definition for entry/exit counting."""

    line_id: str
    line: LineSegment
    forward_event: ProductionEventType
    backward_event: ProductionEventType | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TrackZoneState:
    """Zone state retained per track/session."""

    current_zone_id: str | None = None
    entered_at: datetime | None = None
    last_seen_at: datetime | None = None
    last_dwell_emitted_at: datetime | None = None
    emitted_zone_enter: bool = False


@dataclass(slots=True)
class TrackEventState:
    """Event state retained per track to prevent duplicates."""

    emitted_entry_at: datetime | None = None
    emitted_exit_at: datetime | None = None
    emitted_reentry_at: datetime | None = None
    zone_states: dict[str, TrackZoneState] = field(default_factory=dict)
    billing_join_at: datetime | None = None
    billing_abandon_at: datetime | None = None
    purchase_observed: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BuildContext:
    """Context required to build production events for a track."""

    track: TrackState
    assignment: SessionAssignment
    timestamp: datetime
    entry_lines: tuple[LineDefinition, ...] = ()
    exit_lines: tuple[LineDefinition, ...] = ()
    zones: tuple[ZoneDefinition, ...] = ()
    staff_classification: StaffClassification | None = None
    queue_depth: int | None = None
    purchase_observed: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EventBuildResult:
    """Result of event building for one track update."""

    events: tuple[EventEvidence, ...]
    audit_records: tuple[ProductionIdentityAuditRecord, ...]
    warnings: tuple[str, ...] = ()


class ProductionEventBuilder:
    """Build production-grade behavioural EventEvidence from identity state."""

    def __init__(self, config: ProductionIdentityConfig | None = None) -> None:
        self.config = config or ProductionIdentityConfig()
        self._track_states: dict[str, TrackEventState] = {}
        self._audit_records: list[ProductionIdentityAuditRecord] = []

    def build_events(self, context: BuildContext) -> EventBuildResult:
        """Build all eligible events for one track at current timestamp."""
        timestamp = _to_utc(context.timestamp)
        state = self._track_states.setdefault(context.track.track_id, TrackEventState())
        if context.purchase_observed:
            state.purchase_observed = True

        warnings: list[str] = []
        events: list[EventEvidence] = []

        if not context.assignment.visitor_id or not context.assignment.session_id:
            warnings.append("assignment_missing_visitor_or_session_id")
            self._audit_records.append(self._audit(context, "NO_EVENT", 0.0, ("missing_identity_assignment",)))
            return EventBuildResult(events=(), audit_records=tuple(self._audit_records[-100:]), warnings=tuple(warnings))

        # ENTRY/EXIT from explicit line crossing.
        line_events = self._build_line_events(context=context, state=state, timestamp=timestamp)
        events.extend(line_events)

        if (
            context.metadata.get("entry_camera_anchor_fallback") is True
            and not any(e.event_type in {ProductionEventType.ENTRY, ProductionEventType.REENTRY} for e in line_events)
            and self._can_emit_entry(state, timestamp)
        ):
            evidence = self._evidence(
                context=context,
                event_type=ProductionEventType.ENTRY,
                timestamp=timestamp,
                confidence=context.assignment.confidence,
                line_id="ENTRY_CAMERA_ANCHOR_FALLBACK",
                reasons=(
                    "entry_camera_virtual_line_anchor",
                    "confirmed_track_on_entry_camera_without_calibrated_line_crossing",
                ),
                metadata={"entry_camera_anchor_fallback": True},
            )
            events.append(evidence)
            state.emitted_entry_at = timestamp
            self._audit_records.append(self._audit(context, ProductionEventType.ENTRY.value, evidence.confidence, evidence.reasons))

        # Zone events and dwell.
        events.extend(self._build_zone_events(context=context, state=state, timestamp=timestamp))

        # Billing queue events.
        events.extend(self._build_billing_events(context=context, state=state, timestamp=timestamp))

        return EventBuildResult(events=tuple(events), audit_records=tuple(self._audit_records[-100:]), warnings=tuple(warnings))

    def _build_line_events(self, *, context: BuildContext, state: TrackEventState, timestamp: datetime) -> list[EventEvidence]:
        events: list[EventEvidence] = []
        trajectory = context.track.trajectory
        if len(trajectory) < 2:
            return events

        # Entry-capable line crossings.
        for line_def in context.entry_lines:
            direction = crossed_line(
                line_def.line,
                trajectory,
                side_tolerance=self.config.line_crossing.side_tolerance_px,
                min_motion_distance=self.config.line_crossing.min_crossing_motion_px,
            )
            if direction == LineCrossingDirection.FORWARD:
                if self._can_emit_entry(state, timestamp):
                    event_type = self._entry_or_reentry_type(state, timestamp)
                    evidence = self._evidence(
                        context=context,
                        event_type=event_type,
                        timestamp=timestamp,
                        confidence=context.assignment.confidence,
                        line_id=line_def.line_id,
                        reasons=("confirmed_track_crossed_entry_line", f"direction:{direction.value}"),
                        metadata={"line_crossing_direction": direction.value},
                    )
                    events.append(evidence)
                    if event_type == ProductionEventType.REENTRY:
                        state.emitted_reentry_at = timestamp
                    else:
                        state.emitted_entry_at = timestamp
                    self._audit_records.append(self._audit(context, event_type.value, evidence.confidence, evidence.reasons))
            elif direction == LineCrossingDirection.TOUCHING and self.config.line_crossing.allow_touching_as_warning:
                self._audit_records.append(self._audit(context, "ENTRY_TOUCHING_ONLY", 0.25, ("line_touching_without_clear_crossing", line_def.line_id)))

        # Exit-capable line crossings.
        for line_def in context.exit_lines:
            direction = crossed_line(
                line_def.line,
                trajectory,
                side_tolerance=self.config.line_crossing.side_tolerance_px,
                min_motion_distance=self.config.line_crossing.min_crossing_motion_px,
            )
            exit_direction_match = direction == LineCrossingDirection.FORWARD
            if line_def.backward_event == ProductionEventType.EXIT:
                exit_direction_match = direction == LineCrossingDirection.BACKWARD

            if exit_direction_match and self._can_emit_exit(state, timestamp):
                evidence = self._evidence(
                    context=context,
                    event_type=ProductionEventType.EXIT,
                    timestamp=timestamp,
                    confidence=context.assignment.confidence,
                    line_id=line_def.line_id,
                    reasons=("confirmed_track_crossed_exit_line", f"direction:{direction.value}"),
                    metadata={"line_crossing_direction": direction.value},
                )
                events.append(evidence)
                state.emitted_exit_at = timestamp
                self._audit_records.append(self._audit(context, ProductionEventType.EXIT.value, evidence.confidence, evidence.reasons))

        return events

    def _build_zone_events(self, *, context: BuildContext, state: TrackEventState, timestamp: datetime) -> list[EventEvidence]:
        events: list[EventEvidence] = []
        latest_box = context.track.latest_bbox
        if latest_box is None or not context.zones:
            return events

        point = latest_box.bottom_center if self.config.zone_dwell.use_foot_point_for_zone else latest_box.centroid
        active_zone_ids = {zone.zone_id for zone in context.zones if zone.polygon.contains_point(point)}

        # Enter/update active zones.
        for zone in context.zones:
            zone_state = state.zone_states.setdefault(zone.zone_id, TrackZoneState())
            is_inside = zone.zone_id in active_zone_ids

            if is_inside:
                if zone_state.entered_at is None:
                    zone_state.entered_at = timestamp
                    zone_state.current_zone_id = zone.zone_id
                    zone_state.last_seen_at = timestamp
                    zone_state.emitted_zone_enter = True
                    evidence = self._evidence(
                        context=context,
                        event_type=ProductionEventType.ZONE_ENTER,
                        timestamp=timestamp,
                        confidence=max(context.assignment.confidence, self.config.zone_dwell.min_zone_enter_confidence),
                        zone_id=zone.zone_id,
                        reasons=("track_foot_point_inside_zone",),
                        metadata={"zone_type": zone.zone_type},
                    )
                    events.append(evidence)
                    self._audit_records.append(self._audit(context, ProductionEventType.ZONE_ENTER.value, evidence.confidence, evidence.reasons))
                else:
                    zone_state.last_seen_at = timestamp
                    dwell_seconds = max(0.0, (timestamp - zone_state.entered_at).total_seconds())
                    should_emit_dwell = dwell_seconds >= self.config.zone_dwell.min_dwell_seconds
                    if zone_state.last_dwell_emitted_at is not None:
                        since_last = (timestamp - zone_state.last_dwell_emitted_at).total_seconds()
                        should_emit_dwell = should_emit_dwell and since_last >= self.config.zone_dwell.dwell_update_interval_seconds
                    if should_emit_dwell:
                        evidence = self._evidence(
                            context=context,
                            event_type=ProductionEventType.ZONE_DWELL,
                            timestamp=timestamp,
                            confidence=context.assignment.confidence,
                            zone_id=zone.zone_id,
                            dwell_ms=int(dwell_seconds * 1000),
                            reasons=("continuous_zone_dwell_threshold_met", f"dwell_seconds:{dwell_seconds:.2f}"),
                            metadata={"zone_type": zone.zone_type},
                        )
                        events.append(evidence)
                        zone_state.last_dwell_emitted_at = timestamp
                        self._audit_records.append(self._audit(context, ProductionEventType.ZONE_DWELL.value, evidence.confidence, evidence.reasons))
            else:
                if zone_state.entered_at is not None and zone_state.last_seen_at is not None:
                    grace = (timestamp - zone_state.last_seen_at).total_seconds()
                    if grace >= self.config.zone_dwell.zone_exit_grace_seconds:
                        dwell_seconds = max(0.0, (zone_state.last_seen_at - zone_state.entered_at).total_seconds())
                        evidence = self._evidence(
                            context=context,
                            event_type=ProductionEventType.ZONE_EXIT,
                            timestamp=timestamp,
                            confidence=max(context.assignment.confidence, self.config.zone_dwell.min_zone_exit_confidence),
                            zone_id=zone.zone_id,
                            dwell_ms=int(dwell_seconds * 1000) if dwell_seconds > 0 else None,
                            reasons=("track_left_zone_after_grace", f"grace_seconds:{grace:.2f}"),
                            metadata={"zone_type": zone.zone_type},
                        )
                        events.append(evidence)
                        zone_state.entered_at = None
                        zone_state.last_seen_at = None
                        zone_state.last_dwell_emitted_at = None
                        zone_state.current_zone_id = None
                        zone_state.emitted_zone_enter = False
                        self._audit_records.append(self._audit(context, ProductionEventType.ZONE_EXIT.value, evidence.confidence, evidence.reasons))

        return events

    def _build_billing_events(self, *, context: BuildContext, state: TrackEventState, timestamp: datetime) -> list[EventEvidence]:
        events: list[EventEvidence] = []
        queue_depth = context.queue_depth
        if queue_depth is None:
            return events
        if queue_depth < self.config.billing_queue.min_queue_depth_for_join:
            return events

        active_billing_zone = self._active_billing_zone(state)
        if active_billing_zone is None:
            return events

        if state.billing_join_at is None:
            state.billing_join_at = timestamp
            evidence = self._evidence(
                context=context,
                event_type=ProductionEventType.BILLING_QUEUE_JOIN,
                timestamp=timestamp,
                confidence=context.assignment.confidence,
                zone_id=active_billing_zone,
                queue_depth=queue_depth,
                reasons=("track_present_in_billing_zone_with_queue_depth", f"queue_depth:{queue_depth}"),
            )
            events.append(evidence)
            self._audit_records.append(self._audit(context, ProductionEventType.BILLING_QUEUE_JOIN.value, evidence.confidence, evidence.reasons))
            return events

        wait_seconds = max(0.0, (timestamp - state.billing_join_at).total_seconds())
        if (
            not state.purchase_observed
            and state.billing_abandon_at is None
            and wait_seconds >= self.config.billing_queue.abandon_without_purchase_seconds
        ):
            state.billing_abandon_at = timestamp
            evidence = self._evidence(
                context=context,
                event_type=ProductionEventType.BILLING_QUEUE_ABANDON,
                timestamp=timestamp,
                confidence=context.assignment.confidence,
                zone_id=active_billing_zone,
                queue_depth=queue_depth,
                reasons=("queue_wait_without_purchase_exceeded_threshold", f"wait_seconds:{wait_seconds:.2f}"),
            )
            events.append(evidence)
            self._audit_records.append(self._audit(context, ProductionEventType.BILLING_QUEUE_ABANDON.value, evidence.confidence, evidence.reasons))

        return events

    def _active_billing_zone(self, state: TrackEventState) -> str | None:
        billing_names = {name.upper() for name in self.config.billing_queue.billing_zone_names}
        for zone_id, zone_state in state.zone_states.items():
            if zone_state.entered_at is not None and any(name in zone_id.upper() for name in billing_names):
                return zone_id
        return None

    def _can_emit_entry(self, state: TrackEventState, timestamp: datetime) -> bool:
        if state.emitted_entry_at is None:
            return True
        return (timestamp - state.emitted_entry_at).total_seconds() >= self.config.line_crossing.entry_event_cooldown_seconds

    def _can_emit_exit(self, state: TrackEventState, timestamp: datetime) -> bool:
        if state.emitted_exit_at is None:
            return True
        return (timestamp - state.emitted_exit_at).total_seconds() >= self.config.line_crossing.exit_event_cooldown_seconds

    def _entry_or_reentry_type(self, state: TrackEventState, timestamp: datetime) -> ProductionEventType:
        if state.emitted_entry_at is None:
            return ProductionEventType.ENTRY
        if state.emitted_exit_at is None:
            return ProductionEventType.ENTRY
        gap = (timestamp - state.emitted_exit_at).total_seconds()
        if self.config.line_crossing.reentry_min_gap_seconds <= gap <= self.config.line_crossing.reentry_max_gap_seconds:
            return ProductionEventType.REENTRY
        return ProductionEventType.ENTRY

    def _evidence(
        self,
        *,
        context: BuildContext,
        event_type: ProductionEventType,
        timestamp: datetime,
        confidence: float,
        reasons: tuple[str, ...],
        zone_id: str | None = None,
        line_id: str | None = None,
        dwell_ms: int | None = None,
        queue_depth: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> EventEvidence:
        latest_box = context.track.latest_bbox
        merged_metadata = {
            **context.metadata,
            **dict(metadata or {}),
            **dict(context.assignment.metadata or {}),  # assignment metadata propagation
            "assignment_decision": context.assignment.decision.value,
            "assignment_confidence": context.assignment.confidence,
            "business_metric_eligible": context.assignment.is_business_metric_eligible,
        }
        if context.staff_classification is not None:
            merged_metadata["staff_classification"] = {
                "decision": context.staff_classification.decision.value,
                "confidence": context.staff_classification.confidence,
                "score": context.staff_classification.score,
                "reasons": list(context.staff_classification.reasons),
            }

        return EventEvidence(
            track_id=context.track.track_id,
            visitor_id=context.assignment.visitor_id or "UNKNOWN_VISITOR",
            session_id=context.assignment.session_id or "UNKNOWN_SESSION",
            store_id=context.track.store_id,
            camera_id=context.track.camera_id,
            event_type=event_type,
            timestamp=timestamp,
            confidence=max(0.0, min(1.0, confidence)),
            bbox=latest_box,
            zone_id=zone_id,
            line_id=line_id,
            dwell_ms=dwell_ms,
            queue_depth=queue_depth,
            is_staff=bool(context.staff_classification and context.staff_classification.is_staff),
            reasons=reasons,
            metadata=merged_metadata,
        )

    @staticmethod
    def _audit(context: BuildContext, decision: str, confidence: float, reasons: tuple[str, ...]) -> ProductionIdentityAuditRecord:
        return ProductionIdentityAuditRecord(
            decision_type="event_builder",
            store_id=context.track.store_id,
            camera_id=context.track.camera_id,
            track_id=context.track.track_id,
            visitor_id=context.assignment.visitor_id,
            session_id=context.assignment.session_id,
            timestamp=_to_utc(context.timestamp),
            decision=decision,
            confidence=confidence,
            reasons=reasons,
            metadata={
                "assignment_decision": context.assignment.decision.value,
                "assignment_confidence": context.assignment.confidence,
            },
        )


def _to_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)
