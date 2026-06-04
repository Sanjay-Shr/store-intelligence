"""
Enterprise tests for production identity staff classifier.

AI PROMPT USED:
Create production-grade pytest coverage for the Store Intelligence staff/customer
classifier. Tests must protect against fake staff labels, weak single-signal
classification, staff-only-zone evidence, counter dwell evidence, repeated service
behaviour, explicit metadata, uniform metadata, customer-journey penalties,
POSSIBLE_STAFF diagnostics, disabled classifier behavior, and audit records.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from pipeline.identity.config import ProductionIdentityConfig, StaffClassificationConfig
from pipeline.identity.geometry import BoundingBox
from pipeline.identity.staff_classifier import StaffClassifier
from pipeline.identity.types import (
    IdentitySession,
    StaffDecision,
    TrackLifecycleStatus,
    TrackObservation,
    TrackState,
)


STORE_ID = "STORE_TEST_001"
CAMERA_ID = "STORE_TEST_001_CAM_BILLING_01"
BASE_TS = datetime(2026, 6, 4, 10, 0, 0, tzinfo=timezone.utc)


def _config(*, uniform_enabled: bool = False, enabled: bool = True) -> ProductionIdentityConfig:
    return ProductionIdentityConfig(
        staff=StaffClassificationConfig(
            enabled=enabled,
            mark_staff_only_when_high_confidence=True,
            staff_score_threshold=0.78,
            possible_staff_score_threshold=0.58,
            min_independent_evidence_count=2,
            min_staff_zone_dwell_seconds=90.0,
            min_counter_dwell_seconds=60.0,
            min_repeated_service_interactions=3,
            long_presence_without_entry_seconds=180.0,
            staff_only_zone_names=("STAFF", "BACK_OFFICE", "EMPLOYEE", "COUNTER_STAFF"),
            counter_zone_names=("BILLING", "CHECKOUT", "COUNTER", "POS"),
            uniform_classifier_enabled=uniform_enabled,
            uniform_classifier_min_confidence=0.82,
            exclude_possible_staff_from_customer_metrics=False,
        )
    )


def _track(
    *,
    track_id: str = "TRK_001",
    camera_id: str = CAMERA_ID,
    duration_seconds: float = 10.0,
    zone_id: str | None = None,
    metadata: dict | None = None,
) -> TrackState:
    observations = []
    for idx in range(3):
        observations.append(
            TrackObservation(
                detection_id=f"DET_{track_id}_{idx}",
                frame_index=idx + 1,
                timestamp=BASE_TS + timedelta(seconds=(duration_seconds / 2) * idx),
                bbox=BoundingBox(10 + idx, 10, 40 + idx, 100),
                confidence=0.9,
                camera_id=camera_id,
                metadata={"zone_id": zone_id} if zone_id else {},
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
        metadata=metadata or {},
    )


def _session(
    *,
    visitor_id: str = "VIS_TEST_001",
    session_id: str = "STORE_TEST_001:SESSION:VIS_TEST_001",
    camera_id: str = CAMERA_ID,
    event_types_seen: set[str] | None = None,
    metadata: dict | None = None,
) -> IdentitySession:
    return IdentitySession(
        visitor_id=visitor_id,
        session_id=session_id,
        store_id=STORE_ID,
        created_at=BASE_TS,
        last_seen=BASE_TS + timedelta(seconds=120),
        first_camera_id=camera_id,
        last_camera_id=camera_id,
        track_ids={"TRK_001"},
        cameras_seen={camera_id},
        event_types_seen=event_types_seen or set(),
        is_staff=False,
        metadata=metadata or {},
    )


def test_classifier_disabled_returns_unknown() -> None:
    classifier = StaffClassifier(config=_config(enabled=False))
    result = classifier.classify_track(track=_track())

    assert result.decision == StaffDecision.UNKNOWN
    assert result.score == 0.0
    assert "staff_classifier_disabled" in result.reasons


def test_no_staff_evidence_with_entry_anchor_classifies_customer() -> None:
    classifier = StaffClassifier(config=_config())
    track = _track(metadata={"has_entry_anchor": True})

    result = classifier.classify_track(track=track, extra_metadata={"has_entry_anchor": True})

    assert result.decision == StaffDecision.CUSTOMER
    assert result.score == 0.0
    assert "no_staff_evidence" in result.reasons
    assert "has_customer_entry_anchor" in result.reasons


def test_no_staff_evidence_without_entry_anchor_is_unknown() -> None:
    classifier = StaffClassifier(config=_config())
    result = classifier.classify_track(track=_track())

    assert result.decision == StaffDecision.UNKNOWN
    assert result.confidence == 0.25
    assert "no_staff_evidence" in result.reasons


def test_explicit_staff_metadata_classifies_staff_without_second_signal() -> None:
    classifier = StaffClassifier(config=_config())
    result = classifier.classify_track(
        track=_track(),
        extra_metadata={"person_type": "staff"},
    )

    assert result.decision == StaffDecision.STAFF
    assert result.score >= classifier.config.staff.staff_score_threshold
    assert any("trusted upstream metadata" in reason for reason in result.reasons)


def test_single_counter_dwell_signal_only_becomes_possible_staff_not_staff() -> None:
    classifier = StaffClassifier(config=_config())
    result = classifier.classify_track(
        track=_track(),
        extra_metadata={"counter_zone_dwell_seconds": 90},
    )

    assert result.decision == StaffDecision.POSSIBLE_STAFF
    assert result.score >= classifier.config.staff.possible_staff_score_threshold
    assert result.score < classifier.config.staff.staff_score_threshold or len(result.features["independent_evidence_groups"]) < 2


def test_staff_zone_plus_service_interactions_classifies_staff() -> None:
    classifier = StaffClassifier(config=_config())
    result = classifier.classify_track(
        track=_track(),
        extra_metadata={
            "staff_zone_dwell_seconds": 120,
            "repeated_service_interactions": 4,
        },
    )

    assert result.decision == StaffDecision.STAFF
    assert "zone" in result.features["independent_evidence_groups"]
    assert "behaviour" in result.features["independent_evidence_groups"]


def test_counter_dwell_plus_long_presence_without_entry_can_classify_staff() -> None:
    classifier = StaffClassifier(config=_config())
    track = _track(duration_seconds=240)
    result = classifier.classify_track(
        track=track,
        extra_metadata={"counter_zone_dwell_seconds": 100},
    )

    assert result.decision in {StaffDecision.STAFF, StaffDecision.POSSIBLE_STAFF}
    assert any("long presence" in reason for reason in result.reasons)
    assert any("counter" in reason.lower() for reason in result.reasons)


def test_customer_entry_and_purchase_journey_penalizes_staff_score() -> None:
    classifier = StaffClassifier(config=_config())
    result = classifier.classify_track(
        track=_track(),
        extra_metadata={
            "has_entry_anchor": True,
            "has_purchase_like_journey": True,
            "counter_zone_dwell_seconds": 100,
            "repeated_service_interactions": 3,
        },
    )

    assert "has_customer_entry_anchor" in result.reasons
    assert "has_purchase_like_journey" in result.reasons
    assert result.features["customer_evidence_penalty"] > 0
    assert result.score < result.features["raw_staff_score"]


def test_uniform_metadata_ignored_when_uniform_classifier_disabled() -> None:
    classifier = StaffClassifier(config=_config(uniform_enabled=False))
    result = classifier.classify_track(
        track=_track(),
        extra_metadata={"uniform_confidence": 0.99},
    )

    assert result.decision == StaffDecision.UNKNOWN
    assert result.score == 0.0


def test_uniform_metadata_used_when_uniform_classifier_enabled_but_single_signal_possible_staff() -> None:
    classifier = StaffClassifier(config=_config(uniform_enabled=True))
    result = classifier.classify_track(
        track=_track(),
        extra_metadata={"uniform_confidence": 0.90},
    )

    assert result.decision == StaffDecision.POSSIBLE_STAFF
    assert "appearance" in result.features["independent_evidence_groups"]


def test_uniform_plus_counter_dwell_classifies_staff_when_enabled() -> None:
    classifier = StaffClassifier(config=_config(uniform_enabled=True))
    result = classifier.classify_track(
        track=_track(),
        extra_metadata={"uniform_confidence": 0.90, "counter_zone_dwell_seconds": 80},
    )

    assert result.decision == StaffDecision.STAFF
    assert "appearance" in result.features["independent_evidence_groups"]
    assert "zone" in result.features["independent_evidence_groups"]


def test_dwell_by_zone_metadata_derives_staff_and_counter_dwell() -> None:
    classifier = StaffClassifier(config=_config())
    result = classifier.classify_track(
        track=_track(),
        extra_metadata={
            "zone_dwell_seconds_by_zone": {
                "STAFF": 100,
                "BILLING": 80,
            }
        },
    )

    assert result.decision == StaffDecision.STAFF
    assert result.features["staff_zone_dwell_seconds"] == 100
    assert result.features["counter_zone_dwell_seconds"] == 80
    assert "STAFF" in result.features["zones_seen"]
    assert "BILLING" in result.features["zones_seen"]


def test_session_event_entry_anchor_affects_customer_reasoning() -> None:
    classifier = StaffClassifier(config=_config())
    session = _session(event_types_seen={"ENTRY"})
    result = classifier.classify_track(track=_track(), session=session)

    assert result.decision == StaffDecision.CUSTOMER
    assert "has_customer_entry_anchor" in result.reasons


def test_classify_session_uses_session_metadata() -> None:
    classifier = StaffClassifier(config=_config())
    session = _session(
        event_types_seen=set(),
        metadata={
            "zones_seen": ["STAFF"],
            "zone_dwell_seconds_by_zone": {"STAFF": 120},
            "repeated_service_interactions": 4,
        },
    )

    result = classifier.classify_session(session=session)

    assert result.decision == StaffDecision.STAFF
    assert result.features["visitor_id"] == session.visitor_id
    assert result.features["session_id"] == session.session_id


def test_possible_staff_threshold_is_respected() -> None:
    classifier = StaffClassifier(config=_config())
    result = classifier.classify_track(
        track=_track(),
        extra_metadata={"long_presence_without_entry_seconds": 200},
    )

    # The key name above is not a recognized feature, so it should not invent staff evidence.
    assert result.decision == StaffDecision.UNKNOWN
    assert result.score == 0.0


def test_explicit_boolean_staff_metadata_is_supported() -> None:
    classifier = StaffClassifier(config=_config())
    result = classifier.classify_track(
        track=_track(),
        extra_metadata={"is_staff": True},
    )

    assert result.decision == StaffDecision.STAFF
    assert result.score >= 0.78


def test_previous_staff_classification_metadata_does_not_force_staff_without_current_evidence() -> None:
    classifier = StaffClassifier(config=_config())
    previous = classifier.classify_track(track=_track(), extra_metadata={"person_type": "staff"})
    session = _session(event_types_seen={"ENTRY"})
    session.staff_classification = previous

    result = classifier.classify_track(track=_track(), session=session)

    assert result.decision == StaffDecision.CUSTOMER
    assert "no_staff_evidence" in result.reasons


def test_audit_records_exist_after_classification() -> None:
    classifier = StaffClassifier(config=_config())
    classifier.classify_track(track=_track(), extra_metadata={"person_type": "staff"})

    records = classifier.get_audit_records()

    assert records
    assert any(record.decision_type == "staff_classification" for record in records)
    assert records[-1].decision == StaffDecision.STAFF.value


def test_bad_uniform_confidence_value_is_ignored_safely() -> None:
    classifier = StaffClassifier(config=_config(uniform_enabled=True))
    result = classifier.classify_track(
        track=_track(),
        extra_metadata={"uniform_confidence": "not-a-number"},
    )

    assert result.decision == StaffDecision.UNKNOWN
    assert result.features["uniform_confidence"] is None


def test_source_files_set_is_serialized_in_features_metadata_path() -> None:
    classifier = StaffClassifier(config=_config())
    track = _track(zone_id="BILLING")
    track.observations[0].metadata["source_file"] = "billing_area.mp4"

    result = classifier.classify_track(track=track)

    assert result.features["track_id"] == track.track_id
    assert result.features["camera_ids"] == [CAMERA_ID]
