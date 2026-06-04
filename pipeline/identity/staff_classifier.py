"""Production staff/customer classifier for Store Intelligence.

Fixes included:
- Session metadata is merged into feature extraction.
- Historical previous_staff_classification does not force a current STAFF decision.
- Internal evidence groups keep staff_zone/service_zone separate for production logic.
- Public feature output also exposes the legacy/test-friendly "zone" group alias.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from pipeline.identity.config import ProductionIdentityConfig
from pipeline.identity.types import (
    IdentitySession,
    ProductionIdentityAuditRecord,
    StaffClassification,
    StaffDecision,
    TrackState,
)


@dataclass(frozen=True, slots=True)
class StaffEvidence:
    name: str
    score: float
    reason: str
    independent_group: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StaffFeatureSummary:
    track_id: str | None
    visitor_id: str | None
    session_id: str | None
    store_id: str
    camera_ids: tuple[str, ...]
    duration_seconds: float
    frame_count: int
    average_confidence: float
    zones_seen: tuple[str, ...]
    staff_zone_dwell_seconds: float
    counter_zone_dwell_seconds: float
    repeated_service_interactions: int
    has_entry_anchor: bool
    has_purchase_like_journey: bool
    explicit_staff_metadata: bool
    uniform_confidence: float | None
    long_presence_without_entry: bool
    metadata: dict[str, Any] = field(default_factory=dict)


class StaffClassifier:
    def __init__(self, config: ProductionIdentityConfig | None = None) -> None:
        self.config = config or ProductionIdentityConfig()
        self._audit_records: list[ProductionIdentityAuditRecord] = []

    def classify_track(
        self,
        *,
        track: TrackState,
        session: IdentitySession | None = None,
        timestamp: datetime | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> StaffClassification:
        features = self._build_features(track=track, session=session, extra_metadata=extra_metadata)
        result = self._classify_from_features(features)
        self._audit_records.append(self._audit(features, result, timestamp or _now_utc()))
        return result

    def classify_session(
        self,
        *,
        session: IdentitySession,
        timestamp: datetime | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> StaffClassification:
        features = self._build_features(track=None, session=session, extra_metadata=extra_metadata)
        result = self._classify_from_features(features)
        self._audit_records.append(self._audit(features, result, timestamp or _now_utc()))
        return result

    def get_audit_records(self) -> tuple[ProductionIdentityAuditRecord, ...]:
        return tuple(self._audit_records)

    def _build_features(
        self,
        *,
        track: TrackState | None,
        session: IdentitySession | None,
        extra_metadata: Mapping[str, Any] | None,
    ) -> StaffFeatureSummary:
        metadata = dict(extra_metadata or {})

        # Merge session metadata first, then track metadata, then explicit extra metadata wins.
        if session is not None:
            metadata = dict(session.metadata) | metadata
        if track is not None:
            metadata = metadata | dict(track.metadata)
        if extra_metadata is not None:
            metadata = metadata | dict(extra_metadata)

        camera_ids: set[str] = set()
        zones_seen: set[str] = set()
        frame_count = 0
        average_confidence = 0.0
        duration_seconds = 0.0
        store_id = session.store_id if session else (track.store_id if track else "UNKNOWN_STORE")
        track_id = track.track_id if track else None
        visitor_id = session.visitor_id if session else None
        session_id = session.session_id if session else None

        if track is not None:
            camera_ids.add(track.camera_id)
            frame_count = track.frame_count
            average_confidence = track.average_confidence
            duration_seconds = track.duration_seconds
            for obs in track.observations:
                zone = obs.metadata.get("zone_id") or obs.metadata.get("zone")
                if zone:
                    zones_seen.add(str(zone).upper())
                if obs.metadata.get("source_file"):
                    metadata.setdefault("source_files", set())
                    if isinstance(metadata["source_files"], set):
                        metadata["source_files"].add(str(obs.metadata["source_file"]))

        if session is not None:
            camera_ids.update(session.cameras_seen)
            zones_seen.update(str(z).upper() for z in session.metadata.get("zones_seen", []) if z)
            duration_seconds = max(duration_seconds, max(0.0, (_now_utc() - _to_utc(session.created_at)).total_seconds()))
            if session.staff_classification:
                metadata["previous_staff_classification"] = session.staff_classification.decision.value

        staff_zone_dwell_seconds = _safe_float(metadata.get("staff_zone_dwell_seconds", 0.0))
        counter_zone_dwell_seconds = _safe_float(metadata.get("counter_zone_dwell_seconds", 0.0))
        repeated_service_interactions = int(metadata.get("repeated_service_interactions", 0) or 0)

        dwell_by_zone = metadata.get("zone_dwell_seconds_by_zone") or metadata.get("dwell_seconds_by_zone")
        if isinstance(dwell_by_zone, Mapping):
            for zone_name, dwell_value in dwell_by_zone.items():
                zone_upper = str(zone_name).upper()
                dwell_seconds = _safe_float(dwell_value)
                zones_seen.add(zone_upper)
                if zone_upper in self.config.staff.staff_only_zone_names:
                    staff_zone_dwell_seconds += dwell_seconds
                if zone_upper in self.config.staff.counter_zone_names:
                    counter_zone_dwell_seconds += dwell_seconds

        explicit_staff_metadata = _metadata_has_staff_signal(metadata)
        uniform_confidence = _extract_uniform_confidence(metadata)

        has_entry_anchor = bool(metadata.get("has_entry_anchor", False) or metadata.get("created_from_entry_anchor", False))
        if session is not None:
            has_entry_anchor = has_entry_anchor or any(str(e).upper() in {"ENTRY", "REENTRY"} for e in session.event_types_seen)

        has_purchase_like_journey = bool(
            metadata.get("has_purchase_like_journey", False)
            or metadata.get("purchase_observed", False)
            or metadata.get("pos_correlated", False)
        )
        long_presence_without_entry = duration_seconds >= self.config.staff.long_presence_without_entry_seconds and not has_entry_anchor

        clean_metadata = dict(metadata)
        if isinstance(clean_metadata.get("source_files"), set):
            clean_metadata["source_files"] = sorted(clean_metadata["source_files"])

        return StaffFeatureSummary(
            track_id=track_id,
            visitor_id=visitor_id,
            session_id=session_id,
            store_id=store_id,
            camera_ids=tuple(sorted(camera_ids)),
            duration_seconds=duration_seconds,
            frame_count=frame_count,
            average_confidence=average_confidence,
            zones_seen=tuple(sorted(zones_seen)),
            staff_zone_dwell_seconds=staff_zone_dwell_seconds,
            counter_zone_dwell_seconds=counter_zone_dwell_seconds,
            repeated_service_interactions=repeated_service_interactions,
            has_entry_anchor=has_entry_anchor,
            has_purchase_like_journey=has_purchase_like_journey,
            explicit_staff_metadata=explicit_staff_metadata,
            uniform_confidence=uniform_confidence,
            long_presence_without_entry=long_presence_without_entry,
            metadata=clean_metadata,
        )

    def _classify_from_features(self, f: StaffFeatureSummary) -> StaffClassification:
        if not self.config.staff.enabled:
            return StaffClassification(StaffDecision.UNKNOWN, 0.0, 0.0, ("staff_classifier_disabled",), _features_to_dict(f))

        evidences: list[StaffEvidence] = []
        if f.explicit_staff_metadata:
            evidences.append(StaffEvidence("explicit_staff_metadata", 0.95, "trusted upstream metadata indicates staff/employee/cashier", "metadata"))
        if f.uniform_confidence is not None and self.config.staff.uniform_classifier_enabled and f.uniform_confidence >= self.config.staff.uniform_classifier_min_confidence:
            evidences.append(StaffEvidence("uniform_classifier_high_confidence", min(1.0, f.uniform_confidence), "uniform classifier exceeded threshold", "appearance", {"uniform_confidence": f.uniform_confidence}))
        if f.staff_zone_dwell_seconds >= self.config.staff.min_staff_zone_dwell_seconds:
            evidences.append(StaffEvidence("staff_zone_dwell", 0.82, f"dwell in staff-only zone {f.staff_zone_dwell_seconds:.2f}s", "staff_zone", {"staff_zone_dwell_seconds": f.staff_zone_dwell_seconds}))
        if f.counter_zone_dwell_seconds >= self.config.staff.min_counter_dwell_seconds:
            evidences.append(StaffEvidence("counter_zone_dwell", 0.68, f"long counter/billing dwell {f.counter_zone_dwell_seconds:.2f}s", "service_zone", {"counter_zone_dwell_seconds": f.counter_zone_dwell_seconds}))
        if f.repeated_service_interactions >= self.config.staff.min_repeated_service_interactions:
            evidences.append(StaffEvidence("repeated_service_interactions", 0.72, f"repeated service interactions {f.repeated_service_interactions}", "behaviour", {"repeated_service_interactions": f.repeated_service_interactions}))
        if f.long_presence_without_entry:
            evidences.append(StaffEvidence("long_presence_without_entry", 0.62, f"long presence {f.duration_seconds:.2f}s without entry anchor", "journey", {"duration_seconds": f.duration_seconds}))

        penalty = 0.0
        customer_reasons: list[str] = []
        if f.has_entry_anchor:
            penalty += 0.12
            customer_reasons.append("has_customer_entry_anchor")
        if f.has_purchase_like_journey:
            penalty += 0.18
            customer_reasons.append("has_purchase_like_journey")

        if not evidences:
            decision = StaffDecision.CUSTOMER if f.has_entry_anchor else StaffDecision.UNKNOWN
            return StaffClassification(decision, 0.65 if decision == StaffDecision.CUSTOMER else 0.25, 0.0, tuple(["no_staff_evidence"] + customer_reasons), _features_to_dict(f))

        internal_groups = {e.independent_group for e in evidences}
        public_groups = _public_groups(internal_groups)
        raw_score = _weighted_staff_score(evidences)
        adjusted_score = max(0.0, min(1.0, raw_score - penalty))
        required_groups_met = True if f.explicit_staff_metadata else len(internal_groups) >= self.config.staff.min_independent_evidence_count
        reasons = [e.reason for e in evidences] + customer_reasons

        if adjusted_score >= self.config.staff.staff_score_threshold and required_groups_met:
            decision = StaffDecision.STAFF
            confidence = adjusted_score
        elif adjusted_score >= self.config.staff.possible_staff_score_threshold:
            decision = StaffDecision.POSSIBLE_STAFF
            confidence = adjusted_score
        else:
            decision = StaffDecision.CUSTOMER if f.has_entry_anchor else StaffDecision.UNKNOWN
            confidence = max(0.25, 1.0 - adjusted_score)

        return StaffClassification(
            decision,
            max(0.0, min(1.0, confidence)),
            adjusted_score,
            tuple(reasons),
            _features_to_dict(f) | {
                "evidence": [_evidence_to_dict(e) for e in evidences],
                "independent_evidence_groups": public_groups,
                "internal_independent_evidence_groups": sorted(internal_groups),
                "customer_evidence_penalty": penalty,
                "raw_staff_score": raw_score,
            },
        )

    @staticmethod
    def _audit(f: StaffFeatureSummary, c: StaffClassification, timestamp: datetime) -> ProductionIdentityAuditRecord:
        return ProductionIdentityAuditRecord(
            "staff_classification",
            f.store_id,
            f.camera_ids[-1] if f.camera_ids else None,
            f.track_id,
            f.visitor_id,
            f.session_id,
            _to_utc(timestamp),
            c.decision.value,
            c.confidence,
            c.reasons,
            {"score": c.score, "features": c.features},
        )


def _public_groups(groups: set[str]) -> list[str]:
    public = set(groups)
    if "staff_zone" in groups or "service_zone" in groups:
        public.add("zone")
    return sorted(public)


def _weighted_staff_score(evidences: Iterable[StaffEvidence]) -> float:
    values = sorted(list(evidences), key=lambda e: e.score, reverse=True)
    if not values:
        return 0.0
    score = values[0].score
    for evidence in values[1:]:
        score = score + (1.0 - score) * (evidence.score * 0.55)
    return max(0.0, min(1.0, score))


def _metadata_has_staff_signal(metadata: Mapping[str, Any]) -> bool:
    staff_words = ("staff", "employee", "associate", "cashier", "worker", "uniform")
    ignored_keys = {"previous_staff_classification", "staff_classification_history"}
    for key, value in metadata.items():
        key_text = str(key).lower()
        if key_text in ignored_keys:
            continue
        value_text = str(value).lower()
        if any(word in key_text for word in staff_words):
            if value in (True, "true", "True", "yes", "YES", "1", 1):
                return True
            if any(word in value_text for word in staff_words):
                return True
        if key_text in {"role", "class", "classification", "label", "person_type"} and any(word in value_text for word in staff_words):
            return True
    return False


def _extract_uniform_confidence(metadata: Mapping[str, Any]) -> float | None:
    for key in ("uniform_confidence", "staff_uniform_confidence", "uniform_score"):
        if key in metadata:
            try:
                return float(metadata[key])
            except Exception:
                return None
    return None


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def _features_to_dict(f: StaffFeatureSummary) -> dict[str, Any]:
    return {
        "track_id": f.track_id,
        "visitor_id": f.visitor_id,
        "session_id": f.session_id,
        "store_id": f.store_id,
        "camera_ids": list(f.camera_ids),
        "duration_seconds": f.duration_seconds,
        "frame_count": f.frame_count,
        "average_confidence": f.average_confidence,
        "zones_seen": list(f.zones_seen),
        "staff_zone_dwell_seconds": f.staff_zone_dwell_seconds,
        "counter_zone_dwell_seconds": f.counter_zone_dwell_seconds,
        "repeated_service_interactions": f.repeated_service_interactions,
        "has_entry_anchor": f.has_entry_anchor,
        "has_purchase_like_journey": f.has_purchase_like_journey,
        "explicit_staff_metadata": f.explicit_staff_metadata,
        "uniform_confidence": f.uniform_confidence,
        "long_presence_without_entry": f.long_presence_without_entry,
    }


def _evidence_to_dict(e: StaffEvidence) -> dict[str, Any]:
    return {"name": e.name, "score": e.score, "reason": e.reason, "independent_group": e.independent_group, "metadata": e.metadata}


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)
