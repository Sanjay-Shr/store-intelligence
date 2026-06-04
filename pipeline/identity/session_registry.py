"""
Production global session registry for Store Intelligence identity tracking.

This module owns global visitor/session identity across cameras. It prevents
camera-local tracks from inflating customer counts and prevents risky merges that
would collapse real group members.

Responsibilities:
    - create visitor/session IDs from confirmed entry anchors,
    - attach non-entry tracks to existing sessions only when re-ID + topology
      evidence is strong enough,
    - keep ambiguous tracks out of business metrics unless policy allows,
    - preserve staff/customer classification on sessions,
    - maintain active/session-expired state,
    - emit audit records for every identity decision.

Production safety principles:
    - ENTRY/REENTRY anchors are authoritative for customer count.
    - Never merge two independent ENTRY anchors.
    - If cross-camera identity is ambiguous, return AMBIGUOUS instead of merging.
    - If no safe entry anchor exists, follow UnknownIdentityPolicy.
    - All accepted links preserve reason metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable
from uuid import uuid4

from pipeline.identity.config import ProductionIdentityConfig, UnknownIdentityPolicy
from pipeline.identity.reid import ReIdMatcher, update_embedding_ema
from pipeline.identity.types import (
    IdentityLinkDecision,
    IdentityLinkResult,
    IdentitySession,
    ProductionIdentityAuditRecord,
    StaffClassification,
    StaffDecision,
    TrackState,
)


@dataclass(frozen=True, slots=True)
class SessionAssignment:
    """Result of assigning a track to an identity session."""

    decision: IdentityLinkDecision
    visitor_id: str | None
    session_id: str | None
    confidence: float
    track_id: str
    store_id: str
    camera_id: str
    reasons: tuple[str, ...] = ()
    is_business_metric_eligible: bool = False
    session: IdentitySession | None = None
    link_result: IdentityLinkResult | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RegistrySnapshot:
    """Debug/audit snapshot of registry state."""

    active_session_count: int
    total_session_count: int
    sessions_by_store: dict[str, int]
    staff_session_count: int
    ambiguous_assignment_count: int
    low_confidence_assignment_count: int


class SessionRegistry:
    """Production global identity/session registry."""

    def __init__(self, config: ProductionIdentityConfig | None = None, reid_matcher: ReIdMatcher | None = None) -> None:
        self.config = config or ProductionIdentityConfig()
        self.reid_matcher = reid_matcher or ReIdMatcher(config=self.config)
        self._sessions: dict[str, IdentitySession] = {}
        self._active_session_ids_by_store: dict[str, set[str]] = {}
        self._track_to_session_id: dict[str, str] = {}
        self._assignments: list[SessionAssignment] = []
        self._audit_records: list[ProductionIdentityAuditRecord] = []

    def assign_track(
        self,
        *,
        track: TrackState,
        timestamp: datetime,
        has_entry_anchor: bool,
        event_type: str | None = None,
        staff_classification: StaffClassification | None = None,
    ) -> SessionAssignment:
        """
        Assign a confirmed track to a global session.

        Args:
            track: confirmed/lost/terminated single-camera track.
            timestamp: decision timestamp.
            has_entry_anchor: True when event builder detected an ENTRY/REENTRY
                line crossing for this track. This creates a new authoritative
                session and must not be merged into another entry anchor.
            event_type: optional event type being emitted/considered.
            staff_classification: optional staff/customer decision.
        """
        timestamp = _to_utc(timestamp)

        existing_session_id = self._track_to_session_id.get(track.track_id)
        if existing_session_id and existing_session_id in self._sessions:
            session = self._sessions[existing_session_id]
            self._update_session(session, track=track, timestamp=timestamp, event_type=event_type, staff_classification=staff_classification)
            assignment = SessionAssignment(
                decision=IdentityLinkDecision.SAME_VISITOR,
                visitor_id=session.visitor_id,
                session_id=session.session_id,
                confidence=1.0,
                track_id=track.track_id,
                store_id=track.store_id,
                camera_id=track.camera_id,
                reasons=("track_already_assigned_to_session",),
                is_business_metric_eligible=not session.is_staff,
                session=session,
            )
            self._record_assignment(assignment, timestamp)
            return assignment

        if has_entry_anchor:
            session = self._create_session_from_entry_anchor(track=track, timestamp=timestamp, event_type=event_type, staff_classification=staff_classification)
            assignment = SessionAssignment(
                decision=IdentityLinkDecision.NEW_VISITOR,
                visitor_id=session.visitor_id,
                session_id=session.session_id,
                confidence=1.0,
                track_id=track.track_id,
                store_id=track.store_id,
                camera_id=track.camera_id,
                reasons=("new_session_from_entry_anchor", "entry_anchors_are_authoritative"),
                is_business_metric_eligible=not session.is_staff,
                session=session,
            )
            self._record_assignment(assignment, timestamp)
            return assignment

        candidate_sessions = self._candidate_sessions_for_track(track, timestamp)
        link_result = self.reid_matcher.choose_identity(
            query_track=track,
            candidate_sessions=candidate_sessions,
            current_timestamp=timestamp,
            query_has_entry_anchor=False,
            require_topology=self.config.cross_camera.require_topology_match,
        )

        if link_result.decision == IdentityLinkDecision.SAME_VISITOR and link_result.session_id:
            session = self._sessions[link_result.session_id]
            self._update_session(session, track=track, timestamp=timestamp, event_type=event_type, staff_classification=staff_classification)
            self._track_to_session_id[track.track_id] = session.session_id
            assignment = SessionAssignment(
                decision=IdentityLinkDecision.SAME_VISITOR,
                visitor_id=session.visitor_id,
                session_id=session.session_id,
                confidence=link_result.confidence,
                track_id=track.track_id,
                store_id=track.store_id,
                camera_id=track.camera_id,
                reasons=link_result.reasons,
                is_business_metric_eligible=not session.is_staff and link_result.confidence >= self.config.event_quality.min_business_metric_confidence,
                session=session,
                link_result=link_result,
                metadata=link_result.metadata,
            )
            self._record_assignment(assignment, timestamp)
            return assignment

        if link_result.decision == IdentityLinkDecision.AMBIGUOUS:
            assignment = SessionAssignment(
                decision=IdentityLinkDecision.AMBIGUOUS,
                visitor_id=None,
                session_id=None,
                confidence=link_result.confidence,
                track_id=track.track_id,
                store_id=track.store_id,
                camera_id=track.camera_id,
                reasons=link_result.reasons,
                is_business_metric_eligible=False,
                link_result=link_result,
                metadata=link_result.metadata | {"business_metric_policy": "ambiguous_identity_excluded"},
            )
            self._record_assignment(assignment, timestamp)
            return assignment

        return self._handle_unknown_identity(track=track, timestamp=timestamp, event_type=event_type, staff_classification=staff_classification, link_result=link_result)

    def expire_sessions(self, *, now: datetime | None = None) -> tuple[str, ...]:
        """Expire inactive sessions from active sets. Historical session objects remain."""
        now = _to_utc(now or datetime.now(timezone.utc))
        expired: list[str] = []
        ttl = self.config.reid.embedding_ttl_seconds

        for session_id, session in self._sessions.items():
            age_seconds = max(0.0, (now - _to_utc(session.last_seen)).total_seconds())
            if age_seconds > ttl:
                active_set = self._active_session_ids_by_store.setdefault(session.store_id, set())
                if session_id in active_set:
                    active_set.remove(session_id)
                    expired.append(session_id)
                    self._audit_records.append(
                        self._audit(
                            decision_type="session_expired",
                            session=session,
                            timestamp=now,
                            decision="EXPIRED",
                            confidence=1.0,
                            reasons=(f"age_seconds:{age_seconds:.2f}", f"ttl_seconds:{ttl:.2f}"),
                        )
                    )
        return tuple(expired)

    def get_session(self, session_id: str) -> IdentitySession | None:
        return self._sessions.get(session_id)

    def get_active_sessions(self, store_id: str | None = None) -> tuple[IdentitySession, ...]:
        if store_id is not None:
            ids = self._active_session_ids_by_store.get(store_id, set())
            return tuple(self._sessions[sid] for sid in ids if sid in self._sessions)
        sessions: list[IdentitySession] = []
        for ids in self._active_session_ids_by_store.values():
            sessions.extend(self._sessions[sid] for sid in ids if sid in self._sessions)
        return tuple(sessions)

    def get_all_sessions(self) -> tuple[IdentitySession, ...]:
        return tuple(self._sessions.values())

    def get_assignments(self) -> tuple[SessionAssignment, ...]:
        return tuple(self._assignments)

    def get_audit_records(self) -> tuple[ProductionIdentityAuditRecord, ...]:
        return tuple(self._audit_records)

    def snapshot(self) -> RegistrySnapshot:
        sessions_by_store: dict[str, int] = {}
        for session in self._sessions.values():
            sessions_by_store[session.store_id] = sessions_by_store.get(session.store_id, 0) + 1
        return RegistrySnapshot(
            active_session_count=sum(len(ids) for ids in self._active_session_ids_by_store.values()),
            total_session_count=len(self._sessions),
            sessions_by_store=sessions_by_store,
            staff_session_count=sum(1 for s in self._sessions.values() if s.is_staff),
            ambiguous_assignment_count=sum(1 for a in self._assignments if a.decision == IdentityLinkDecision.AMBIGUOUS),
            low_confidence_assignment_count=sum(1 for a in self._assignments if a.confidence < self.config.event_quality.min_business_metric_confidence),
        )

    def _create_session_from_entry_anchor(
        self,
        *,
        track: TrackState,
        timestamp: datetime,
        event_type: str | None,
        staff_classification: StaffClassification | None,
    ) -> IdentitySession:
        visitor_id = f"VIS_{track.store_id}_{uuid4().hex[:12].upper()}"
        session_id = f"{track.store_id}:SESSION:{visitor_id}"
        embedding = self.reid_matcher.build_signature_from_track(track).embedding
        is_staff = bool(staff_classification and staff_classification.is_staff)
        session = IdentitySession(
            visitor_id=visitor_id,
            session_id=session_id,
            store_id=track.store_id,
            created_at=timestamp,
            last_seen=timestamp,
            first_camera_id=track.camera_id,
            last_camera_id=track.camera_id,
            track_ids={track.track_id},
            cameras_seen={track.camera_id},
            event_types_seen={event_type} if event_type else set(),
            is_staff=is_staff,
            staff_classification=staff_classification,
            embedding=embedding,
            metadata={
                "created_from_track_id": track.track_id,
                "created_from_entry_anchor": True,
                "production_identity_registry": True,
            },
        )
        self._sessions[session.session_id] = session
        self._active_session_ids_by_store.setdefault(session.store_id, set()).add(session.session_id)
        self._track_to_session_id[track.track_id] = session.session_id
        self._audit_records.append(
            self._audit(
                decision_type="session_created",
                session=session,
                timestamp=timestamp,
                decision="NEW_VISITOR",
                confidence=1.0,
                reasons=("entry_anchor_created_session",),
            )
        )
        return session

    def _update_session(
        self,
        session: IdentitySession,
        *,
        track: TrackState,
        timestamp: datetime,
        event_type: str | None,
        staff_classification: StaffClassification | None,
    ) -> None:
        latest_embedding = self.reid_matcher.build_signature_from_track(track).embedding
        if self.config.reid.update_embedding_with_ema:
            session.embedding = update_embedding_ema(session.embedding, latest_embedding, alpha=self.config.reid.embedding_ema_alpha)
        elif latest_embedding:
            session.embedding = latest_embedding

        session.update_from_track(track_id=track.track_id, camera_id=track.camera_id, timestamp=timestamp, event_type=event_type, embedding=session.embedding)
        if staff_classification:
            session.staff_classification = staff_classification
            if staff_classification.decision == StaffDecision.STAFF:
                session.is_staff = True
        self._active_session_ids_by_store.setdefault(session.store_id, set()).add(session.session_id)

    def _candidate_sessions_for_track(self, track: TrackState, timestamp: datetime) -> tuple[IdentitySession, ...]:
        self.expire_sessions(now=timestamp)
        active = list(self.get_active_sessions(track.store_id))
        # Hard limit for production safety.
        if len(active) > self.config.cross_camera.max_active_sessions_per_store:
            active.sort(key=lambda s: s.last_seen, reverse=True)
            active = active[: self.config.cross_camera.max_active_sessions_per_store]
        return tuple(active)

    def _handle_unknown_identity(
        self,
        *,
        track: TrackState,
        timestamp: datetime,
        event_type: str | None,
        staff_classification: StaffClassification | None,
        link_result: IdentityLinkResult,
    ) -> SessionAssignment:
        policy = self.config.cross_camera.unknown_identity_policy

        if policy == UnknownIdentityPolicy.CREATE_NEW_VISITOR:
            session = self._create_session_from_entry_anchor(
                track=track,
                timestamp=timestamp,
                event_type=event_type,
                staff_classification=staff_classification,
            )
            session.metadata["created_without_entry_anchor"] = True
            assignment = SessionAssignment(
                decision=IdentityLinkDecision.NEW_VISITOR,
                visitor_id=session.visitor_id,
                session_id=session.session_id,
                confidence=max(0.0, 1.0 - link_result.score),
                track_id=track.track_id,
                store_id=track.store_id,
                camera_id=track.camera_id,
                reasons=("unknown_identity_policy_create_new_visitor", *link_result.reasons),
                is_business_metric_eligible=False,
                session=session,
                link_result=link_result,
                metadata={"created_without_entry_anchor": True, "business_metric_policy": "excluded_due_no_entry_anchor"},
            )
            self._record_assignment(assignment, timestamp)
            return assignment

        decision = IdentityLinkDecision.NEW_VISITOR if policy == UnknownIdentityPolicy.KEEP_AS_LOW_CONFIDENCE else IdentityLinkDecision.REJECTED
        assignment = SessionAssignment(
            decision=decision,
            visitor_id=None,
            session_id=None,
            confidence=link_result.confidence,
            track_id=track.track_id,
            store_id=track.store_id,
            camera_id=track.camera_id,
            reasons=(f"unknown_identity_policy:{policy.value}", *link_result.reasons),
            is_business_metric_eligible=False,
            link_result=link_result,
            metadata={"business_metric_policy": "excluded_due_no_entry_anchor"},
        )
        self._record_assignment(assignment, timestamp)
        return assignment

    def _record_assignment(self, assignment: SessionAssignment, timestamp: datetime) -> None:
        self._assignments.append(assignment)
        self._audit_records.append(
            ProductionIdentityAuditRecord(
                decision_type="session_assignment",
                store_id=assignment.store_id,
                camera_id=assignment.camera_id,
                track_id=assignment.track_id,
                visitor_id=assignment.visitor_id,
                session_id=assignment.session_id,
                timestamp=timestamp,
                decision=assignment.decision.value,
                confidence=assignment.confidence,
                reasons=assignment.reasons,
                metadata={
                    "is_business_metric_eligible": assignment.is_business_metric_eligible,
                    **assignment.metadata,
                },
            )
        )

    @staticmethod
    def _audit(
        *,
        decision_type: str,
        session: IdentitySession,
        timestamp: datetime,
        decision: str,
        confidence: float,
        reasons: tuple[str, ...],
    ) -> ProductionIdentityAuditRecord:
        return ProductionIdentityAuditRecord(
            decision_type=decision_type,
            store_id=session.store_id,
            camera_id=session.last_camera_id,
            track_id=None,
            visitor_id=session.visitor_id,
            session_id=session.session_id,
            timestamp=timestamp,
            decision=decision,
            confidence=confidence,
            reasons=reasons,
            metadata={
                "track_ids": sorted(session.track_ids),
                "cameras_seen": sorted(session.cameras_seen),
                "is_staff": session.is_staff,
            },
        )


def _to_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)
