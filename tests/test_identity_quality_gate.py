"""
Enterprise tests for production identity event quality gate.

AI PROMPT USED:
Create production-grade pytest coverage for Store Intelligence event quality gate.
Tests must protect against missing identity, low confidence metrics pollution,
missing line evidence, invalid dwell, invalid billing queue evidence, staff
exclusion, diagnostic-only handling, metadata-size guard, and API conversion.
"""

from __future__ import annotations

from datetime import datetime, timezone

from pipeline.identity.config import (
    BillingQueueConfig,
    EventQualityConfig,
    ProductionIdentityConfig,
    ZoneDwellConfig,
)
from pipeline.identity.geometry import BoundingBox
from pipeline.identity.quality_gate import EventQualityGate
from pipeline.identity.types import (
    EventEvidence,
    EventQualityStatus,
    ProductionEventType,
    RejectionReason,
)


STORE_ID = "STORE_TEST_001"
CAMERA_ID = "STORE_TEST_001_CAM_ENTRY_01"
VISITOR_ID = "VIS_STORE_TEST_001_000001"
SESSION_ID = "STORE_TEST_001:SESSION:VIS_STORE_TEST_001_000001"
BASE_TS = datetime(2026, 6, 4, 10, 0, 0, tzinfo=timezone.utc)


def _config() -> ProductionIdentityConfig:
    return ProductionIdentityConfig(
        event_quality=EventQualityConfig(
            min_event_confidence=0.45,
            min_business_metric_confidence=0.55,
            fail_on_missing_store_id=True,
            fail_on_missing_camera_id=True,
            fail_on_missing_visitor_id=True,
            fail_on_missing_session_id=True,
            require_evidence_metadata=True,
            allow_low_confidence_diagnostics=True,
            diagnostics_do_not_affect_metrics=True,
            max_metadata_bytes=512,
        ),
        zone_dwell=ZoneDwellConfig(min_dwell_seconds=30),
        billing_queue=BillingQueueConfig(min_queue_depth_for_join=1, max_queue_depth_reasonable=50),
    )


def _event(
    *,
    event_type: ProductionEventType = ProductionEventType.ENTRY,
    store_id: str = STORE_ID,
    camera_id: str = CAMERA_ID,
    visitor_id: str = VISITOR_ID,
    session_id: str = SESSION_ID,
    confidence: float = 0.9,
    zone_id: str | None = None,
    line_id: str | None = "ENTRY_LINE_01",
    dwell_ms: int | None = None,
    queue_depth: int | None = None,
    is_staff: bool = False,
    reasons: tuple[str, ...] = ("confirmed_track_crossed_entry_line",),
    metadata: dict | None = None,
) -> EventEvidence:
    return EventEvidence(
        track_id="TRK_001",
        visitor_id=visitor_id,
        session_id=session_id,
        store_id=store_id,
        camera_id=camera_id,
        event_type=event_type,
        timestamp=BASE_TS,
        confidence=confidence,
        bbox=BoundingBox(10, 10, 40, 100),
        zone_id=zone_id,
        line_id=line_id,
        dwell_ms=dwell_ms,
        queue_depth=queue_depth,
        is_staff=is_staff,
        reasons=reasons,
        metadata=metadata or {"assignment_decision": "SAME_VISITOR", "business_metric_eligible": True},
    )


def test_valid_entry_event_passes_quality_gate() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(_event())

    assert decision.allowed
    assert decision.status == EventQualityStatus.PASS
    assert decision.metadata["business_metric_eligible"] is True


def test_missing_store_id_fails() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(_event(store_id=""))

    assert not decision.allowed
    assert decision.status == EventQualityStatus.FAIL
    assert decision.rejection_reason == RejectionReason.QUALITY_GATE_FAILED
    assert decision.reasons == ("missing_store_id",)


def test_missing_camera_id_fails() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(_event(camera_id=""))

    assert not decision.allowed
    assert decision.rejection_reason == RejectionReason.QUALITY_GATE_FAILED
    assert decision.reasons == ("missing_camera_id",)


def test_missing_or_unknown_visitor_id_fails() -> None:
    gate = EventQualityGate(config=_config())

    decision_missing = gate.evaluate(_event(visitor_id=""))
    decision_unknown = gate.evaluate(_event(visitor_id="UNKNOWN_VISITOR"))

    assert not decision_missing.allowed
    assert decision_missing.rejection_reason == RejectionReason.NO_ENTRY_ANCHOR
    assert not decision_unknown.allowed
    assert decision_unknown.rejection_reason == RejectionReason.NO_ENTRY_ANCHOR


def test_missing_or_unknown_session_id_fails() -> None:
    gate = EventQualityGate(config=_config())

    decision_missing = gate.evaluate(_event(session_id=""))
    decision_unknown = gate.evaluate(_event(session_id="UNKNOWN_SESSION"))

    assert not decision_missing.allowed
    assert decision_missing.rejection_reason == RejectionReason.NO_ENTRY_ANCHOR
    assert not decision_unknown.allowed
    assert decision_unknown.rejection_reason == RejectionReason.NO_ENTRY_ANCHOR


def test_low_confidence_event_becomes_diagnostic_and_not_metric_eligible() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(_event(confidence=0.30))

    assert decision.allowed
    assert decision.status == EventQualityStatus.WARN
    assert decision.metadata["diagnostic"] is True
    assert decision.metadata["business_metric_eligible"] is False


def test_low_confidence_event_fails_when_diagnostics_disabled() -> None:
    config = ProductionIdentityConfig(
        event_quality=EventQualityConfig(
            min_event_confidence=0.45,
            allow_low_confidence_diagnostics=False,
        )
    )
    gate = EventQualityGate(config=config)
    decision = gate.evaluate(_event(confidence=0.30))

    assert not decision.allowed
    assert decision.status == EventQualityStatus.FAIL
    assert decision.rejection_reason == RejectionReason.LOW_CONFIDENCE


def test_entry_requires_line_id() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(_event(event_type=ProductionEventType.ENTRY, line_id=None))

    assert not decision.allowed
    assert decision.rejection_reason == RejectionReason.AMBIGUOUS_LINE_CROSSING
    assert decision.reasons == ("ENTRY_missing_line_id",)


def test_exit_requires_line_crossing_reason() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(
        _event(
            event_type=ProductionEventType.EXIT,
            line_id="EXIT_LINE_01",
            reasons=("some_generic_reason",),
        )
    )

    assert not decision.allowed
    assert decision.rejection_reason == RejectionReason.AMBIGUOUS_LINE_CROSSING
    assert decision.reasons == ("EXIT_missing_line_crossing_reason",)


def test_reentry_requires_line_evidence() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(
        _event(
            event_type=ProductionEventType.REENTRY,
            line_id="ENTRY_LINE_01",
            reasons=("confirmed_track_crossed_entry_line",),
        )
    )

    assert decision.allowed


def test_zone_enter_requires_zone_id() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(
        _event(
            event_type=ProductionEventType.ZONE_ENTER,
            zone_id=None,
            line_id=None,
            reasons=("track_foot_point_inside_zone",),
        )
    )

    assert not decision.allowed
    assert decision.rejection_reason == RejectionReason.QUALITY_GATE_FAILED
    assert decision.reasons == ("ZONE_ENTER_missing_zone_id",)


def test_zone_dwell_requires_positive_dwell_ms() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(
        _event(
            event_type=ProductionEventType.ZONE_DWELL,
            zone_id="GROCERY",
            line_id=None,
            dwell_ms=0,
            reasons=("continuous_zone_dwell_threshold_met",),
        )
    )

    assert not decision.allowed
    assert decision.reasons == ("ZONE_DWELL_missing_positive_dwell_ms",)


def test_zone_dwell_requires_minimum_threshold() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(
        _event(
            event_type=ProductionEventType.ZONE_DWELL,
            zone_id="GROCERY",
            line_id=None,
            dwell_ms=10_000,
            reasons=("continuous_zone_dwell_threshold_met",),
        )
    )

    assert not decision.allowed
    assert decision.reasons == ("ZONE_DWELL_below_min_dwell_threshold",)


def test_valid_zone_dwell_passes() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(
        _event(
            event_type=ProductionEventType.ZONE_DWELL,
            zone_id="GROCERY",
            line_id=None,
            dwell_ms=30_000,
            reasons=("continuous_zone_dwell_threshold_met",),
        )
    )

    assert decision.allowed
    assert decision.status == EventQualityStatus.PASS


def test_billing_queue_join_requires_zone_id() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(
        _event(
            event_type=ProductionEventType.BILLING_QUEUE_JOIN,
            zone_id=None,
            line_id=None,
            queue_depth=2,
            reasons=("track_present_in_billing_zone_with_queue_depth",),
        )
    )

    assert not decision.allowed
    assert decision.reasons == ("BILLING_QUEUE_JOIN_missing_billing_zone_id",)


def test_billing_queue_join_requires_queue_depth() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(
        _event(
            event_type=ProductionEventType.BILLING_QUEUE_JOIN,
            zone_id="BILLING",
            line_id=None,
            queue_depth=None,
            reasons=("track_present_in_billing_zone_with_queue_depth",),
        )
    )

    assert not decision.allowed
    assert decision.reasons == ("BILLING_QUEUE_JOIN_missing_queue_depth",)


def test_billing_queue_join_rejects_unreasonable_depth() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(
        _event(
            event_type=ProductionEventType.BILLING_QUEUE_JOIN,
            zone_id="BILLING",
            line_id=None,
            queue_depth=999,
            reasons=("track_present_in_billing_zone_with_queue_depth",),
        )
    )

    assert not decision.allowed
    assert decision.reasons == ("BILLING_QUEUE_JOIN_queue_depth_unreasonable",)


def test_valid_billing_queue_abandon_passes() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(
        _event(
            event_type=ProductionEventType.BILLING_QUEUE_ABANDON,
            zone_id="BILLING",
            line_id=None,
            queue_depth=3,
            reasons=("queue_wait_without_purchase_exceeded_threshold",),
        )
    )

    assert decision.allowed
    assert decision.status == EventQualityStatus.PASS


def test_missing_evidence_reasons_fails_when_required() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(_event(reasons=()))

    assert not decision.allowed
    assert decision.reasons == ("ENTRY_missing_line_crossing_reason",)


def test_metadata_size_guard_rejects_large_metadata() -> None:
    gate = EventQualityGate(config=_config())
    huge_metadata = {"assignment_decision": "SAME_VISITOR", "business_metric_eligible": True, "blob": "x" * 2000}
    decision = gate.evaluate(_event(metadata=huge_metadata))

    assert not decision.allowed
    assert decision.rejection_reason == RejectionReason.QUALITY_GATE_FAILED
    assert decision.reasons[0].startswith("metadata_too_large")


def test_staff_event_allowed_for_audit_but_not_business_metric() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(_event(is_staff=True))

    assert decision.allowed
    assert decision.status == EventQualityStatus.WARN
    assert decision.metadata["business_metric_eligible"] is False


def test_ambiguous_assignment_event_allowed_for_audit_not_metric() -> None:
    gate = EventQualityGate(config=_config())
    decision = gate.evaluate(
        _event(metadata={"assignment_decision": "AMBIGUOUS", "business_metric_eligible": True})
    )

    assert decision.allowed
    assert decision.status == EventQualityStatus.WARN
    assert decision.metadata["business_metric_eligible"] is False


def test_evaluate_batch_separates_accepted_diagnostics_and_rejected() -> None:
    gate = EventQualityGate(config=_config())
    valid = _event()
    diagnostic = _event(confidence=0.3)
    rejected = _event(visitor_id="UNKNOWN_VISITOR")

    result = gate.evaluate_batch([valid, diagnostic, rejected])

    assert result.accepted_count == 1
    assert result.diagnostic_count == 1
    assert result.rejected_count == 1
    assert len(result.decisions) == 3
    assert result.audit_records


def test_to_api_events_omits_rejected_and_marks_diagnostics() -> None:
    gate = EventQualityGate(config=_config())
    valid = _event()
    diagnostic = _event(confidence=0.3)
    rejected = _event(visitor_id="UNKNOWN_VISITOR")

    api_events = gate.to_api_events([valid, diagnostic, rejected], event_id_prefix="TEST_EVT")

    assert len(api_events) == 2
    assert api_events[0]["event_id"] == "TEST_EVT_000000000001"
    assert api_events[1]["metadata"]["diagnostic_only"] is True
    assert api_events[1]["metadata"]["business_metric_eligible"] is False


def test_api_event_conversion_preserves_required_schema_fields() -> None:
    gate = EventQualityGate(config=_config())
    api_events = gate.to_api_events([_event()], event_id_prefix="SCHEMA_EVT")

    event = api_events[0]
    assert set(event) >= {
        "event_id",
        "store_id",
        "camera_id",
        "visitor_id",
        "event_type",
        "timestamp",
        "zone_id",
        "dwell_ms",
        "is_staff",
        "confidence",
        "metadata",
    }
    assert event["event_type"] == "ENTRY"
    assert event["metadata"]["production_identity_layer"] is True


def test_audit_records_available_after_evaluation() -> None:
    gate = EventQualityGate(config=_config())
    gate.evaluate(_event())

    records = gate.get_audit_records()

    assert records
    assert any(record.decision_type == "event_quality_gate" for record in records)
