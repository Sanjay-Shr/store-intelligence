"""
Enterprise tests for production identity session registry.

AI PROMPT USED:
Create production-grade pytest coverage for the Store Intelligence global session
registry. Tests must protect against duplicate visitor counts, unsafe cross-camera
merges, ambiguous identity links, missing entry anchors, staff preservation,
session expiry, business-metric eligibility, and audit evidence.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from pipeline.identity.camera_topology import (
    CameraEdge,
    CameraNode,
    CameraTopology,
    HandoffWindow,
    TopologyRegistry,
)
from pipeline.identity.config import (
    CrossCameraConfig,
    EventQualityConfig,
    ProductionIdentityConfig,
    ReIdConfig,
    UnknownIdentityPolicy,
)
from pipeline.identity.geometry import BoundingBox
from pipeline.identity.reid import ReIdMatcher
from pipeline.identity.session_registry import SessionRegistry
from pipeline.identity.types import (
    CameraRole,
    IdentityLinkDecision,
    StaffClassification,
    StaffDecision,
    TrackLifecycleStatus,
    TrackObservation,
    TrackState,
)


STORE_ID = "STORE_TEST_001"
ENTRY_CAM = "STORE_TEST_001_CAM_ENTRY_01"
ZONE_CAM = "STORE_TEST_001_CAM_ZONE_01"
BILLING_CAM = "STORE_TEST_001_CAM_BILLING_01"
UNKNOWN_CAM = "STORE_TEST_001_CAM_UNKNOWN_99"
BASE_TS = datetime(2026, 6, 4, 10, 0, 0, tzinfo=timezone.utc)


def _config(policy: UnknownIdentityPolicy = UnknownIdentityPolicy.DROP_FROM_CUSTOMER_METRICS) -> ProductionIdentityConfig:
    return ProductionIdentityConfig(
        cross_camera=CrossCameraConfig(
            enabled=True,
            max_handoff_seconds=300,
            min_same_visitor_score=0.60,
            min_embedding_similarity=0.60,
            strong_embedding_similarity=0.78,
            max_ambiguous_candidate_gap=0.04,
            allow_geometry_only_linking=True,
            geometry_only_max_handoff_seconds=90,
            require_topology_match=True,
            unknown_identity_policy=policy,
            never_merge_two_entry_anchors=True,
            preserve_group_members=True,
        ),
        reid=ReIdConfig(
            enabled=True,
            embedding_ttl_seconds=60,
            update_embedding_with_ema=True,
            embedding_ema_alpha=0.5,
        ),
        event_quality=EventQualityConfig(
            min_business_metric_confidence=0.55,
        ),
    )


def _topology_registry() -> TopologyRegistry:
    topology = CameraTopology(store_id=STORE_ID)
    topology.add_node(CameraNode.from_role(store_id=STORE_ID, camera_id=ENTRY_CAM, role=CameraRole.ENTRY))
    topology.add_node(CameraNode.from_role(store_id=STORE_ID, camera_id=ZONE_CAM, role=CameraRole.ZONE))
    topology.add_node(CameraNode.from_role(store_id=STORE_ID, camera_id=BILLING_CAM, role=CameraRole.BILLING))
    topology.add_node(CameraNode.from_role(store_id=STORE_ID, camera_id=UNKNOWN_CAM, role=CameraRole.UNKNOWN))
    topology.add_edge(CameraEdge(ENTRY_CAM, ZONE_CAM, HandoffWindow(0, 180), confidence=1.0, reason="entry_to_zone"))
    topology.add_edge(CameraEdge(ZONE_CAM, BILLING_CAM, HandoffWindow(0, 300), confidence=1.0, reason="zone_to_billing"))
    registry = TopologyRegistry()
    registry.add(topology)
    return registry


def _track(
    *,
    track_id: str,
    camera_id: str,
    start_frame: int = 1,
    x: float = 10,
    embedding: tuple[float, ...] | None = (0.9, 0.1, 0.0),
    status: TrackLifecycleStatus = TrackLifecycleStatus.CONFIRMED,
) -> TrackState:
    observations = []
    for idx in range(3):
        frame_index = start_frame + idx
        observations.append(
            TrackObservation(
                detection_id=f"DET_{track_id}_{idx}",
                frame_index=frame_index,
                timestamp=BASE_TS + timedelta(seconds=frame_index),
                bbox=BoundingBox(x + idx * 2, 10, x + 20 + idx * 2, 70),
                confidence=0.9,
                camera_id=camera_id,
                embedding=embedding,
                metadata={"color_histogram": [0.7, 0.2, 0.1]},
            )
        )
    return TrackState(
        track_id=track_id,
        store_id=STORE_ID,
        camera_id=camera_id,
        status=status,
        observations=observations,
        created_at=observations[0].timestamp,
        updated_at=observations[-1].timestamp,
    )


def _registry(policy: UnknownIdentityPolicy = UnknownIdentityPolicy.DROP_FROM_CUSTOMER_METRICS) -> SessionRegistry:
    config = _config(policy=policy)
    matcher = ReIdMatcher(config=config, topology_registry=_topology_registry())
    return SessionRegistry(config=config, reid_matcher=matcher)


def test_entry_anchor_creates_authoritative_new_session() -> None:
    registry = _registry()
    track = _track(track_id="TRK_ENTRY", camera_id=ENTRY_CAM)

    assignment = registry.assign_track(
        track=track,
        timestamp=BASE_TS + timedelta(seconds=5),
        has_entry_anchor=True,
        event_type="ENTRY",
    )

    assert assignment.decision == IdentityLinkDecision.NEW_VISITOR
    assert assignment.visitor_id is not None
    assert assignment.session_id is not None
    assert assignment.is_business_metric_eligible
    assert assignment.session is not None
    assert assignment.session.first_camera_id == ENTRY_CAM
    assert assignment.session.track_ids == {"TRK_ENTRY"}


def test_same_track_reuses_existing_session_without_new_visitor() -> None:
    registry = _registry()
    track = _track(track_id="TRK_ENTRY", camera_id=ENTRY_CAM)

    first = registry.assign_track(track=track, timestamp=BASE_TS + timedelta(seconds=5), has_entry_anchor=True, event_type="ENTRY")
    second = registry.assign_track(track=track, timestamp=BASE_TS + timedelta(seconds=6), has_entry_anchor=False, event_type="ZONE_ENTER")

    assert second.decision == IdentityLinkDecision.SAME_VISITOR
    assert second.session_id == first.session_id
    assert len(registry.get_all_sessions()) == 1


def test_non_entry_track_links_to_existing_session_when_reid_and_topology_match() -> None:
    registry = _registry()
    entry_track = _track(track_id="TRK_ENTRY", camera_id=ENTRY_CAM, embedding=(0.9, 0.1, 0.0))
    zone_track = _track(track_id="TRK_ZONE", camera_id=ZONE_CAM, start_frame=10, x=30, embedding=(0.9, 0.1, 0.0))

    entry_assignment = registry.assign_track(track=entry_track, timestamp=BASE_TS + timedelta(seconds=5), has_entry_anchor=True, event_type="ENTRY")
    zone_assignment = registry.assign_track(track=zone_track, timestamp=BASE_TS + timedelta(seconds=12), has_entry_anchor=False, event_type="ZONE_ENTER")

    assert zone_assignment.decision == IdentityLinkDecision.SAME_VISITOR
    assert zone_assignment.session_id == entry_assignment.session_id
    assert zone_assignment.visitor_id == entry_assignment.visitor_id
    assert zone_assignment.is_business_metric_eligible
    assert zone_assignment.confidence >= registry.config.event_quality.min_business_metric_confidence


def test_two_entry_anchors_are_never_merged_even_with_same_embedding() -> None:
    registry = _registry()
    first_track = _track(track_id="TRK_ENTRY_A", camera_id=ENTRY_CAM, x=10, embedding=(0.9, 0.1, 0.0))
    second_track = _track(track_id="TRK_ENTRY_B", camera_id=ENTRY_CAM, x=45, embedding=(0.9, 0.1, 0.0))

    first = registry.assign_track(track=first_track, timestamp=BASE_TS + timedelta(seconds=5), has_entry_anchor=True, event_type="ENTRY")
    second = registry.assign_track(track=second_track, timestamp=BASE_TS + timedelta(seconds=6), has_entry_anchor=True, event_type="ENTRY")

    assert first.session_id != second.session_id
    assert first.visitor_id != second.visitor_id
    assert len(registry.get_all_sessions()) == 2


def test_unknown_non_entry_identity_is_rejected_by_default_policy() -> None:
    registry = _registry(policy=UnknownIdentityPolicy.DROP_FROM_CUSTOMER_METRICS)
    orphan_track = _track(track_id="TRK_ORPHAN", camera_id=ZONE_CAM, embedding=(0.1, 0.1, 0.9))

    assignment = registry.assign_track(track=orphan_track, timestamp=BASE_TS + timedelta(seconds=10), has_entry_anchor=False, event_type="ZONE_ENTER")

    assert assignment.decision == IdentityLinkDecision.REJECTED
    assert assignment.visitor_id is None
    assert assignment.session_id is None
    assert not assignment.is_business_metric_eligible
    assert "business_metric_policy" in assignment.metadata


def test_unknown_identity_create_new_policy_creates_session_but_excludes_from_metrics() -> None:
    registry = _registry(policy=UnknownIdentityPolicy.CREATE_NEW_VISITOR)
    orphan_track = _track(track_id="TRK_ORPHAN", camera_id=ZONE_CAM, embedding=(0.1, 0.1, 0.9))

    assignment = registry.assign_track(track=orphan_track, timestamp=BASE_TS + timedelta(seconds=10), has_entry_anchor=False, event_type="ZONE_ENTER")

    assert assignment.decision == IdentityLinkDecision.NEW_VISITOR
    assert assignment.session is not None
    assert assignment.session.metadata["created_without_entry_anchor"] is True
    assert not assignment.is_business_metric_eligible


def test_topology_blocks_implausible_cross_camera_handoff() -> None:
    registry = _registry()
    entry_track = _track(track_id="TRK_ENTRY", camera_id=ENTRY_CAM, embedding=(0.9, 0.1, 0.0))
    unknown_track = _track(track_id="TRK_UNKNOWN", camera_id=UNKNOWN_CAM, start_frame=10, embedding=(0.9, 0.1, 0.0))

    registry.assign_track(track=entry_track, timestamp=BASE_TS + timedelta(seconds=5), has_entry_anchor=True, event_type="ENTRY")
    assignment = registry.assign_track(track=unknown_track, timestamp=BASE_TS + timedelta(seconds=12), has_entry_anchor=False, event_type="ZONE_ENTER")

    assert assignment.decision in {IdentityLinkDecision.REJECTED, IdentityLinkDecision.NEW_VISITOR}
    assert not assignment.is_business_metric_eligible
    assert assignment.session_id is None


def test_ambiguous_identity_is_excluded_from_business_metrics() -> None:
    registry = _registry()
    first = _track(track_id="TRK_ENTRY_A", camera_id=ENTRY_CAM, x=10, embedding=(0.9, 0.1, 0.0))
    second = _track(track_id="TRK_ENTRY_B", camera_id=ENTRY_CAM, x=60, embedding=(0.9, 0.1, 0.0))
    query = _track(track_id="TRK_ZONE_QUERY", camera_id=ZONE_CAM, start_frame=10, x=30, embedding=(0.9, 0.1, 0.0))

    registry.assign_track(track=first, timestamp=BASE_TS + timedelta(seconds=5), has_entry_anchor=True, event_type="ENTRY")
    registry.assign_track(track=second, timestamp=BASE_TS + timedelta(seconds=6), has_entry_anchor=True, event_type="ENTRY")
    assignment = registry.assign_track(track=query, timestamp=BASE_TS + timedelta(seconds=12), has_entry_anchor=False, event_type="ZONE_ENTER")

    assert assignment.decision == IdentityLinkDecision.AMBIGUOUS
    assert assignment.session_id is None
    assert not assignment.is_business_metric_eligible
    assert "business_metric_policy" in assignment.metadata


def test_staff_classification_is_preserved_on_session_and_excluded_from_metrics() -> None:
    registry = _registry()
    track = _track(track_id="TRK_STAFF", camera_id=ENTRY_CAM)
    staff = StaffClassification(
        decision=StaffDecision.STAFF,
        confidence=0.95,
        score=0.95,
        reasons=("explicit_staff_metadata",),
    )

    assignment = registry.assign_track(track=track, timestamp=BASE_TS + timedelta(seconds=5), has_entry_anchor=True, event_type="ENTRY", staff_classification=staff)

    assert assignment.session is not None
    assert assignment.session.is_staff
    assert assignment.session.staff_classification == staff
    assert not assignment.is_business_metric_eligible


def test_session_embedding_updates_with_ema_on_linked_track() -> None:
    registry = _registry()
    entry_track = _track(track_id="TRK_ENTRY", camera_id=ENTRY_CAM, embedding=(1.0, 0.0, 0.0))
    zone_track = _track(track_id="TRK_ZONE", camera_id=ZONE_CAM, start_frame=10, embedding=(0.8, 0.2, 0.0))

    entry_assignment = registry.assign_track(track=entry_track, timestamp=BASE_TS + timedelta(seconds=5), has_entry_anchor=True, event_type="ENTRY")
    old_embedding = entry_assignment.session.embedding
    registry.assign_track(track=zone_track, timestamp=BASE_TS + timedelta(seconds=12), has_entry_anchor=False, event_type="ZONE_ENTER")
    updated = registry.get_session(entry_assignment.session_id)

    assert updated is not None
    assert updated.embedding is not None
    assert old_embedding is not None
    assert updated.embedding != old_embedding


def test_expire_sessions_removes_inactive_sessions_from_active_set_only() -> None:
    registry = _registry()
    track = _track(track_id="TRK_ENTRY", camera_id=ENTRY_CAM)
    assignment = registry.assign_track(track=track, timestamp=BASE_TS + timedelta(seconds=5), has_entry_anchor=True, event_type="ENTRY")

    expired = registry.expire_sessions(now=BASE_TS + timedelta(seconds=120))

    assert assignment.session_id in expired
    assert registry.get_session(assignment.session_id) is not None
    assert assignment.session_id not in {s.session_id for s in registry.get_active_sessions(STORE_ID)}


def test_registry_snapshot_counts_sessions_and_ambiguity() -> None:
    registry = _registry()
    first = _track(track_id="TRK_ENTRY_A", camera_id=ENTRY_CAM, x=10, embedding=(0.9, 0.1, 0.0))
    second = _track(track_id="TRK_ENTRY_B", camera_id=ENTRY_CAM, x=60, embedding=(0.9, 0.1, 0.0))
    query = _track(track_id="TRK_ZONE_QUERY", camera_id=ZONE_CAM, start_frame=10, x=30, embedding=(0.9, 0.1, 0.0))

    registry.assign_track(track=first, timestamp=BASE_TS + timedelta(seconds=5), has_entry_anchor=True, event_type="ENTRY")
    registry.assign_track(track=second, timestamp=BASE_TS + timedelta(seconds=6), has_entry_anchor=True, event_type="ENTRY")
    registry.assign_track(track=query, timestamp=BASE_TS + timedelta(seconds=12), has_entry_anchor=False, event_type="ZONE_ENTER")

    snapshot = registry.snapshot()

    assert snapshot.total_session_count == 2
    assert snapshot.sessions_by_store[STORE_ID] == 2
    assert snapshot.ambiguous_assignment_count >= 1


def test_audit_records_exist_for_session_creation_and_assignment() -> None:
    registry = _registry()
    track = _track(track_id="TRK_ENTRY", camera_id=ENTRY_CAM)
    registry.assign_track(track=track, timestamp=BASE_TS + timedelta(seconds=5), has_entry_anchor=True, event_type="ENTRY")

    records = registry.get_audit_records()

    assert records
    assert any(record.decision_type == "session_created" for record in records)
    assert any(record.decision_type == "session_assignment" for record in records)


def test_get_active_sessions_all_stores_and_specific_store() -> None:
    registry = _registry()
    track = _track(track_id="TRK_ENTRY", camera_id=ENTRY_CAM)
    assignment = registry.assign_track(track=track, timestamp=BASE_TS + timedelta(seconds=5), has_entry_anchor=True, event_type="ENTRY")

    all_active = registry.get_active_sessions()
    store_active = registry.get_active_sessions(STORE_ID)

    assert assignment.session in all_active
    assert assignment.session in store_active


def test_get_assignment_history_records_all_decisions() -> None:
    registry = _registry()
    track = _track(track_id="TRK_ENTRY", camera_id=ENTRY_CAM)
    registry.assign_track(track=track, timestamp=BASE_TS + timedelta(seconds=5), has_entry_anchor=True, event_type="ENTRY")
    registry.assign_track(track=track, timestamp=BASE_TS + timedelta(seconds=6), has_entry_anchor=False, event_type="ZONE_ENTER")

    assignments = registry.get_assignments()

    assert len(assignments) == 2
    assert assignments[0].decision == IdentityLinkDecision.NEW_VISITOR
    assert assignments[1].decision == IdentityLinkDecision.SAME_VISITOR
