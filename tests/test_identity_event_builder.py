"""
Enterprise tests for production identity event builder.

AI PROMPT USED:
Create production-grade pytest coverage for Store Intelligence production event
builder. Tests must protect against fake ENTRY/EXIT events, missing identity,
line-crossing-only entry/exit, re-entry gap handling, zone enter/exit/dwell,
billing queue join/abandon, staff metadata propagation, business metric metadata,
and audit evidence.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from pipeline.identity.config import (
    BillingQueueConfig,
    LineCrossingConfig,
    ProductionIdentityConfig,
    ZoneDwellConfig,
)
from pipeline.identity.event_builder import (
    BuildContext,
    LineDefinition,
    ProductionEventBuilder,
    ZoneDefinition,
)
from pipeline.identity.geometry import BoundingBox, LineSegment, Point, Polygon
from pipeline.identity.session_registry import SessionAssignment
from pipeline.identity.types import (
    IdentityLinkDecision,
    ProductionEventType,
    StaffClassification,
    StaffDecision,
    TrackLifecycleStatus,
    TrackObservation,
    TrackState,
)


STORE_ID = "STORE_TEST_001"
CAMERA_ID = "STORE_TEST_001_CAM_ENTRY_01"
VISITOR_ID = "VIS_STORE_TEST_001_000001"
SESSION_ID = "STORE_TEST_001:SESSION:VIS_STORE_TEST_001_000001"
BASE_TS = datetime(2026, 6, 4, 10, 0, 0, tzinfo=timezone.utc)


def _config() -> ProductionIdentityConfig:
    return ProductionIdentityConfig(
        line_crossing=LineCrossingConfig(
            min_crossing_motion_px=1.0,
            side_tolerance_px=0.01,
            entry_event_cooldown_seconds=30.0,
            exit_event_cooldown_seconds=15.0,
            reentry_min_gap_seconds=20.0,
            reentry_max_gap_seconds=1800.0,
        ),
        zone_dwell=ZoneDwellConfig(
            min_dwell_seconds=30.0,
            dwell_update_interval_seconds=30.0,
            zone_exit_grace_seconds=5.0,
            use_foot_point_for_zone=True,
        ),
        billing_queue=BillingQueueConfig(
            min_queue_presence_seconds=8.0,
            min_queue_depth_for_join=1,
            abandon_without_purchase_seconds=120.0,
            billing_zone_names=("BILLING", "CHECKOUT", "COUNTER", "POS"),
        ),
    )


def _track(*, track_id: str = "TRK_001", camera_id: str = CAMERA_ID, points: list[tuple[float, float]] | None = None) -> TrackState:
    if points is None:
        points = [(5, -10), (5, -2), (5, 10)]
    observations = []
    for idx, (x, bottom_y) in enumerate(points):
        # bbox bottom-center is (x, bottom_y)
        observations.append(
            TrackObservation(
                detection_id=f"DET_{track_id}_{idx}",
                frame_index=idx + 1,
                timestamp=BASE_TS + timedelta(seconds=idx),
                bbox=BoundingBox(x - 5, bottom_y - 50, x + 5, bottom_y),
                confidence=0.9,
                camera_id=camera_id,
                metadata={},
            )
        )
    return TrackState(
        track_id=track_id,
        store_id=STORE_ID,
        camera_id=camera_id,
        status=TrackLifecycleStatus.CONFIRMED,
        observations=observations,
        created_at=observations[0].timestamp,
        updated_at=observations[-1].timestamp,
    )


def _assignment(
    *,
    visitor_id: str | None = VISITOR_ID,
    session_id: str | None = SESSION_ID,
    decision: IdentityLinkDecision = IdentityLinkDecision.SAME_VISITOR,
    confidence: float = 0.9,
    eligible: bool = True,
) -> SessionAssignment:
    return SessionAssignment(
        decision=decision,
        visitor_id=visitor_id,
        session_id=session_id,
        confidence=confidence,
        track_id="TRK_001",
        store_id=STORE_ID,
        camera_id=CAMERA_ID,
        reasons=("test_assignment",),
        is_business_metric_eligible=eligible,
        metadata={"test": True},
    )


def _entry_line() -> LineDefinition:
    return LineDefinition(
        line_id="ENTRY_LINE_01",
        line=LineSegment(Point(0, 0), Point(10, 0)),
        forward_event=ProductionEventType.ENTRY,
    )


def _exit_line() -> LineDefinition:
    return LineDefinition(
        line_id="EXIT_LINE_01",
        line=LineSegment(Point(0, 0), Point(10, 0)),
        forward_event=ProductionEventType.EXIT,
        backward_event=ProductionEventType.EXIT,
    )


def _billing_zone() -> ZoneDefinition:
    return ZoneDefinition(
        zone_id="BILLING",
        polygon=Polygon((Point(0, 0), Point(100, 0), Point(100, 100), Point(0, 100))),
        zone_type="BILLING",
    )


def _grocery_zone() -> ZoneDefinition:
    return ZoneDefinition(
        zone_id="GROCERY",
        polygon=Polygon((Point(0, 0), Point(100, 0), Point(100, 100), Point(0, 100))),
        zone_type="SHOPPING",
    )


def _context(
    *,
    track: TrackState | None = None,
    assignment: SessionAssignment | None = None,
    timestamp: datetime = BASE_TS + timedelta(seconds=2),
    entry_lines: tuple[LineDefinition, ...] = (),
    exit_lines: tuple[LineDefinition, ...] = (),
    zones: tuple[ZoneDefinition, ...] = (),
    queue_depth: int | None = None,
    purchase_observed: bool = False,
    staff_classification: StaffClassification | None = None,
    metadata: dict | None = None,
) -> BuildContext:
    return BuildContext(
        track=track or _track(),
        assignment=assignment or _assignment(),
        timestamp=timestamp,
        entry_lines=entry_lines,
        exit_lines=exit_lines,
        zones=zones,
        queue_depth=queue_depth,
        purchase_observed=purchase_observed,
        staff_classification=staff_classification,
        metadata=metadata or {},
    )


def test_no_identity_assignment_emits_no_events_and_warning() -> None:
    builder = ProductionEventBuilder(config=_config())
    result = builder.build_events(
        _context(assignment=_assignment(visitor_id=None, session_id=None), entry_lines=(_entry_line(),))
    )

    assert result.events == ()
    assert "assignment_missing_visitor_or_session_id" in result.warnings
    assert result.audit_records


def test_entry_emitted_only_when_track_crosses_entry_line_forward() -> None:
    builder = ProductionEventBuilder(config=_config())
    result = builder.build_events(_context(entry_lines=(_entry_line(),)))

    assert len(result.events) == 1
    event = result.events[0]
    assert event.event_type == ProductionEventType.ENTRY
    assert event.line_id == "ENTRY_LINE_01"
    assert "confirmed_track_crossed_entry_line" in event.reasons


def test_no_entry_event_when_no_line_crossing() -> None:
    builder = ProductionEventBuilder(config=_config())
    track = _track(points=[(5, 10), (6, 12), (7, 14)])
    result = builder.build_events(_context(track=track, entry_lines=(_entry_line(),)))

    assert result.events == ()


def test_entry_cooldown_prevents_duplicate_entry_events() -> None:
    builder = ProductionEventBuilder(config=_config())
    context = _context(entry_lines=(_entry_line(),), timestamp=BASE_TS + timedelta(seconds=2))
    first = builder.build_events(context)
    second = builder.build_events(_context(entry_lines=(_entry_line(),), timestamp=BASE_TS + timedelta(seconds=5)))

    assert len(first.events) == 1
    assert second.events == ()


def test_exit_emitted_when_track_crosses_exit_line_backward() -> None:
    builder = ProductionEventBuilder(config=_config())
    track = _track(points=[(5, 10), (5, 2), (5, -10)])
    result = builder.build_events(_context(track=track, exit_lines=(_exit_line(),)))

    assert len(result.events) == 1
    assert result.events[0].event_type == ProductionEventType.EXIT
    assert result.events[0].line_id == "EXIT_LINE_01"


def test_reentry_emitted_after_prior_exit_and_valid_gap() -> None:
    builder = ProductionEventBuilder(config=_config())
    # First entry
    first_entry = builder.build_events(_context(entry_lines=(_entry_line(),), timestamp=BASE_TS + timedelta(seconds=2)))
    assert first_entry.events[0].event_type == ProductionEventType.ENTRY

    # Exit for same track
    exit_track = _track(points=[(5, 10), (5, 2), (5, -10)])
    exit_result = builder.build_events(_context(track=exit_track, exit_lines=(_exit_line(),), timestamp=BASE_TS + timedelta(seconds=40)))
    assert exit_result.events[0].event_type == ProductionEventType.EXIT

    # Re-enter after configured gap
    reentry_track = _track(points=[(5, -10), (5, -2), (5, 10)])
    reentry = builder.build_events(_context(track=reentry_track, entry_lines=(_entry_line(),), timestamp=BASE_TS + timedelta(seconds=70)))

    assert len(reentry.events) == 1
    assert reentry.events[0].event_type == ProductionEventType.REENTRY


def test_zone_enter_emitted_when_track_inside_zone() -> None:
    builder = ProductionEventBuilder(config=_config())
    track = _track(points=[(20, 20), (21, 21), (22, 22)])
    result = builder.build_events(_context(track=track, zones=(_grocery_zone(),)))

    assert len(result.events) == 1
    assert result.events[0].event_type == ProductionEventType.ZONE_ENTER
    assert result.events[0].zone_id == "GROCERY"


def test_zone_dwell_emitted_after_continuous_dwell_threshold() -> None:
    builder = ProductionEventBuilder(config=_config())
    track = _track(points=[(20, 20), (21, 21), (22, 22)])
    first = builder.build_events(_context(track=track, zones=(_grocery_zone(),), timestamp=BASE_TS))
    second = builder.build_events(_context(track=track, zones=(_grocery_zone(),), timestamp=BASE_TS + timedelta(seconds=31)))

    assert any(event.event_type == ProductionEventType.ZONE_ENTER for event in first.events)
    assert any(event.event_type == ProductionEventType.ZONE_DWELL for event in second.events)
    dwell_event = [event for event in second.events if event.event_type == ProductionEventType.ZONE_DWELL][0]
    assert dwell_event.dwell_ms is not None
    assert dwell_event.dwell_ms >= 30_000


def test_zone_exit_emitted_after_leaving_zone_grace() -> None:
    builder = ProductionEventBuilder(config=_config())
    inside_track = _track(points=[(20, 20), (21, 21), (22, 22)])
    outside_track = _track(points=[(200, 200), (201, 201), (202, 202)])

    builder.build_events(_context(track=inside_track, zones=(_grocery_zone(),), timestamp=BASE_TS))
    result = builder.build_events(_context(track=outside_track, zones=(_grocery_zone(),), timestamp=BASE_TS + timedelta(seconds=10)))

    assert any(event.event_type == ProductionEventType.ZONE_EXIT for event in result.events)


def test_billing_queue_join_requires_active_billing_zone() -> None:
    builder = ProductionEventBuilder(config=_config())
    track = _track(points=[(20, 20), (21, 21), (22, 22)])
    # First call enters billing zone and can also join queue because queue depth exists.
    result = builder.build_events(_context(track=track, zones=(_billing_zone(),), queue_depth=3, timestamp=BASE_TS))

    assert any(event.event_type == ProductionEventType.ZONE_ENTER for event in result.events)
    assert any(event.event_type == ProductionEventType.BILLING_QUEUE_JOIN for event in result.events)


def test_billing_queue_join_not_emitted_without_queue_depth() -> None:
    builder = ProductionEventBuilder(config=_config())
    track = _track(points=[(20, 20), (21, 21), (22, 22)])
    result = builder.build_events(_context(track=track, zones=(_billing_zone(),), queue_depth=None, timestamp=BASE_TS))

    assert not any(event.event_type == ProductionEventType.BILLING_QUEUE_JOIN for event in result.events)


def test_billing_queue_abandon_emitted_after_wait_without_purchase() -> None:
    builder = ProductionEventBuilder(config=_config())
    track = _track(points=[(20, 20), (21, 21), (22, 22)])
    builder.build_events(_context(track=track, zones=(_billing_zone(),), queue_depth=2, timestamp=BASE_TS))
    result = builder.build_events(_context(track=track, zones=(_billing_zone(),), queue_depth=2, timestamp=BASE_TS + timedelta(seconds=121)))

    assert any(event.event_type == ProductionEventType.BILLING_QUEUE_ABANDON for event in result.events)


def test_billing_queue_abandon_not_emitted_if_purchase_observed() -> None:
    builder = ProductionEventBuilder(config=_config())
    track = _track(points=[(20, 20), (21, 21), (22, 22)])
    builder.build_events(_context(track=track, zones=(_billing_zone(),), queue_depth=2, timestamp=BASE_TS))
    result = builder.build_events(
        _context(track=track, zones=(_billing_zone(),), queue_depth=2, purchase_observed=True, timestamp=BASE_TS + timedelta(seconds=121))
    )

    assert not any(event.event_type == ProductionEventType.BILLING_QUEUE_ABANDON for event in result.events)


def test_staff_classification_metadata_is_propagated_to_events() -> None:
    builder = ProductionEventBuilder(config=_config())
    staff = StaffClassification(
        decision=StaffDecision.STAFF,
        confidence=0.95,
        score=0.95,
        reasons=("explicit_staff_metadata",),
    )
    result = builder.build_events(_context(entry_lines=(_entry_line(),), staff_classification=staff))

    event = result.events[0]
    assert event.is_staff is True
    assert event.metadata["staff_classification"]["decision"] == "STAFF"
    assert event.metadata["staff_classification"]["confidence"] == 0.95


def test_business_metric_eligibility_metadata_is_propagated() -> None:
    builder = ProductionEventBuilder(config=_config())
    assignment = _assignment(eligible=False, decision=IdentityLinkDecision.AMBIGUOUS)
    result = builder.build_events(_context(entry_lines=(_entry_line(),), assignment=assignment))

    event = result.events[0]
    assert event.metadata["assignment_decision"] == "AMBIGUOUS"
    assert event.metadata["business_metric_eligible"] is False


def test_evidence_to_api_event_contains_production_metadata() -> None:
    builder = ProductionEventBuilder(config=_config())
    result = builder.build_events(_context(entry_lines=(_entry_line(),)))
    api_event = result.events[0].to_api_event("EVT_TEST_001")

    assert api_event["event_id"] == "EVT_TEST_001"
    assert api_event["event_type"] == "ENTRY"
    assert api_event["metadata"]["production_identity_layer"] is True
    assert api_event["metadata"]["track_id"] == "TRK_001"
    assert api_event["metadata"]["session_id"] == SESSION_ID


def test_audit_records_are_created_for_emitted_events() -> None:
    builder = ProductionEventBuilder(config=_config())
    result = builder.build_events(_context(entry_lines=(_entry_line(),)))

    assert result.audit_records
    assert any(record.decision_type == "event_builder" for record in result.audit_records)
    assert any(record.decision == "ENTRY" for record in result.audit_records)


def test_no_zone_events_when_no_latest_bbox() -> None:
    builder = ProductionEventBuilder(config=_config())
    track = TrackState(
        track_id="TRK_EMPTY",
        store_id=STORE_ID,
        camera_id=CAMERA_ID,
        status=TrackLifecycleStatus.CONFIRMED,
        observations=[],
    )
    result = builder.build_events(_context(track=track, zones=(_grocery_zone(),)))

    assert result.events == ()


def test_zone_exit_not_emitted_before_grace_period() -> None:
    builder = ProductionEventBuilder(config=_config())
    inside_track = _track(points=[(20, 20), (21, 21), (22, 22)])
    outside_track = _track(points=[(200, 200), (201, 201), (202, 202)])

    builder.build_events(_context(track=inside_track, zones=(_grocery_zone(),), timestamp=BASE_TS))
    result = builder.build_events(_context(track=outside_track, zones=(_grocery_zone(),), timestamp=BASE_TS + timedelta(seconds=2)))

    assert not any(event.event_type == ProductionEventType.ZONE_EXIT for event in result.events)


def test_repeated_dwell_respects_update_interval() -> None:
    builder = ProductionEventBuilder(config=_config())
    track = _track(points=[(20, 20), (21, 21), (22, 22)])
    builder.build_events(_context(track=track, zones=(_grocery_zone(),), timestamp=BASE_TS))
    first_dwell = builder.build_events(_context(track=track, zones=(_grocery_zone(),), timestamp=BASE_TS + timedelta(seconds=31)))
    second_dwell_too_soon = builder.build_events(_context(track=track, zones=(_grocery_zone(),), timestamp=BASE_TS + timedelta(seconds=45)))

    assert any(event.event_type == ProductionEventType.ZONE_DWELL for event in first_dwell.events)
    assert not any(event.event_type == ProductionEventType.ZONE_DWELL for event in second_dwell_too_soon.events)
