"""Production track lifecycle manager for Store Intelligence identity tracking."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import sqrt
from typing import Any, Iterable, Sequence
from uuid import uuid4

from pipeline.identity.config import ProductionIdentityConfig
from pipeline.identity.geometry import bottom_center_distance, non_max_suppression, trajectory_distance, is_stable_trajectory
from pipeline.identity.types import DetectionCandidate, DetectionSource, ProductionIdentityAuditRecord, RejectionReason, TrackLifecycleStatus, TrackObservation, TrackState, TrackValidationDecision

@dataclass(frozen=True, slots=True)
class AssociationDecision:
    detection_id: str
    track_id: str | None
    matched: bool
    score: float
    reasons: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True, slots=True)
class TrackUpdateResult:
    active_tracks: tuple[TrackState, ...]
    confirmed_tracks: tuple[TrackState, ...]
    lost_tracks: tuple[TrackState, ...]
    terminated_tracks: tuple[TrackState, ...]
    rejected_detections: tuple[dict[str, Any], ...]
    association_decisions: tuple[AssociationDecision, ...]
    audit_records: tuple[ProductionIdentityAuditRecord, ...]

@dataclass(slots=True)
class _MutableTrackStore:
    tracks_by_camera: dict[str, dict[str, TrackState]] = field(default_factory=dict)
    def camera_tracks(self, camera_id: str) -> dict[str, TrackState]:
        return self.tracks_by_camera.setdefault(camera_id, {})

class TrackLifecycleManager:
    def __init__(self, config: ProductionIdentityConfig | None = None) -> None:
        self.config = config or ProductionIdentityConfig()
        self._store = _MutableTrackStore()
        self._terminated_tracks: list[TrackState] = []
        self._audit_records: list[ProductionIdentityAuditRecord] = []

    def update(self, *, store_id: str, camera_id: str, frame_index: int, timestamp: datetime, detections: Iterable[DetectionCandidate], frame_width: int | None = None, frame_height: int | None = None) -> TrackUpdateResult:
        timestamp = _to_utc(timestamp)
        valid, rejected = self._filter_and_dedupe_detections(store_id=store_id, camera_id=camera_id, detections=list(detections), frame_width=frame_width, frame_height=frame_height)
        tracks = self._store.camera_tracks(camera_id)
        decisions: list[AssociationDecision] = []
        used: set[str] = set()
        for det in sorted(valid, key=lambda d: d.confidence, reverse=True):
            decision = self._associate_detection_to_track(detection=det, candidate_tracks=[t for t in tracks.values() if t.status in {TrackLifecycleStatus.CANDIDATE, TrackLifecycleStatus.CONFIRMED, TrackLifecycleStatus.LOST} and t.track_id not in used])
            decisions.append(decision)
            if decision.matched and decision.track_id:
                tr = tracks[decision.track_id]
                tr.add_observation(_observation_from_detection(det))
                tr.status = self._status_after_validation(tr).status
                used.add(tr.track_id)
            else:
                tr = self._create_track_from_detection(det)
                tracks[tr.track_id] = tr
                used.add(tr.track_id)
        self._mark_missing_and_terminate(camera_id=camera_id, frame_index=frame_index, timestamp=timestamp)
        active = tuple(tracks.values())
        return TrackUpdateResult(active, tuple(t for t in active if t.status == TrackLifecycleStatus.CONFIRMED), tuple(t for t in active if t.status == TrackLifecycleStatus.LOST), tuple(t for t in self._terminated_tracks if t.camera_id == camera_id), tuple(rejected), tuple(decisions), tuple(self._audit_records[-1000:]))

    def validate_track(self, track: TrackState) -> TrackValidationDecision:
        return self._status_after_validation(track)

    def get_active_tracks(self, camera_id: str | None = None) -> tuple[TrackState, ...]:
        if camera_id is not None:
            return tuple(self._store.camera_tracks(camera_id).values())
        return tuple(t for cam in self._store.tracks_by_camera.values() for t in cam.values())

    def get_audit_records(self) -> tuple[ProductionIdentityAuditRecord, ...]:
        return tuple(self._audit_records)

    def _filter_and_dedupe_detections(self, *, store_id: str, camera_id: str, detections: list[DetectionCandidate], frame_width: int | None, frame_height: int | None):
        cfg = self.config.detector
        rejected: list[dict[str, Any]] = []
        candidates: list[DetectionCandidate] = []
        max_area = float(frame_width * frame_height) * cfg.max_person_area_ratio if frame_width and frame_height else None
        for d in detections:
            if d.store_id != store_id or d.camera_id != camera_id:
                rejected.append(self._rejected_detection_record(d, RejectionReason.QUALITY_GATE_FAILED, "store_id/camera_id mismatch for frame update")); continue
            if d.confidence < cfg.min_person_confidence:
                rejected.append(self._rejected_detection_record(d, RejectionReason.LOW_CONFIDENCE, f"confidence {d.confidence:.4f} below {cfg.min_person_confidence:.4f}")); continue
            if d.source == DetectionSource.MOTION_FALLBACK and not cfg.allow_motion_fallback:
                rejected.append(self._rejected_detection_record(d, RejectionReason.QUALITY_GATE_FAILED, "motion fallback disabled in production identity config")); continue
            if not d.bbox.is_reasonable_person_box(min_area=cfg.min_person_area, max_area=max_area, min_height=cfg.min_person_height, min_width=cfg.min_person_width, min_aspect_ratio=cfg.min_person_aspect_ratio, max_aspect_ratio=cfg.max_person_aspect_ratio):
                rejected.append(self._rejected_detection_record(d, RejectionReason.INVALID_PERSON_BOX, "bbox failed person geometry sanity checks")); continue
            candidates.append(d)
        if not candidates:
            return [], rejected
        keep = set(non_max_suppression([c.bbox for c in candidates], [c.confidence for c in candidates], iou_threshold=cfg.nms_iou_threshold))
        kept: list[DetectionCandidate] = []
        for idx, c in enumerate(candidates):
            if idx in keep:
                kept.append(c)
            else:
                rejected.append(self._rejected_detection_record(c, RejectionReason.DUPLICATE_TRACK, "suppressed by non-maximum suppression"))
        return kept, rejected

    def _associate_detection_to_track(self, *, detection: DetectionCandidate, candidate_tracks: list[TrackState]) -> AssociationDecision:
        best: TrackState | None = None
        best_score = -1.0
        best_reasons: list[str] = []
        for t in candidate_tracks:
            score, reasons = self._association_score(detection, t)
            if score > best_score:
                best_score, best, best_reasons = score, t, reasons
        if best is None or best_score < 0.35:
            return AssociationDecision(detection.detection_id, None, False, max(0.0, best_score), ("no_track_above_association_threshold",))
        return AssociationDecision(detection.detection_id, best.track_id, True, best_score, tuple(best_reasons))

    def _association_score(self, detection: DetectionCandidate, track: TrackState):
        last = track.last_observation
        if last is None:
            return 0.0, ["track_has_no_observations"]
        reasons: list[str] = []
        iou = detection.bbox.iou(last.bbox)
        dist = bottom_center_distance(detection.bbox, last.bbox)
        gap = detection.frame_index - last.frame_index
        score = 0.0
        if iou >= 0.5:
            score += 0.55; reasons.append(f"high_iou:{iou:.3f}")
        elif iou >= 0.2:
            score += 0.30; reasons.append(f"moderate_iou:{iou:.3f}")
        if dist <= 20:
            score += 0.35; reasons.append(f"near_bottom_center:{dist:.2f}px")
        elif dist <= 75:
            score += 0.25; reasons.append(f"plausible_bottom_center:{dist:.2f}px")
        if 0 <= gap <= self.config.track_lifecycle.max_frame_gap:
            score += 0.10; reasons.append(f"frame_gap_ok:{gap}")
        elif gap < 0:
            score -= 0.50; reasons.append(f"negative_frame_gap:{gap}")
        else:
            score -= 0.15; reasons.append(f"large_frame_gap:{gap}")
        ext_cur = detection.metadata.get("detector_track_id")
        ext_last = last.metadata.get("detector_track_id")
        if ext_cur is not None and ext_last is not None and str(ext_cur) == str(ext_last):
            score += 0.70
            reasons.append(f"detector_track_id_match:{ext_cur}")

        sim = _embedding_similarity(detection.embedding, last.embedding)
        if sim is not None and sim >= 0.95:
            score += 0.45; reasons.append(f"embedding_match:{sim:.3f}")
        elif sim is not None and sim >= 0.80:
            score += 0.30; reasons.append(f"embedding_similar:{sim:.3f}")
        if iou < 0.05 and dist > self.config.track_lifecycle.preserve_group_tracks_min_centroid_distance_px and gap <= 1 and (sim is None or sim < 0.80):
            score -= 0.35; reasons.append("group_safety_far_distinct_candidate")
        return max(0.0, min(1.0, score)), reasons

    def _create_track_from_detection(self, detection: DetectionCandidate) -> TrackState:
        tr = TrackState(f"TRK_{uuid4().hex}", detection.store_id, detection.camera_id, TrackLifecycleStatus.CANDIDATE, [_observation_from_detection(detection)], detection.timestamp, detection.timestamp, metadata={"created_from_detection_id": detection.detection_id, "source": detection.source.value})
        decision = self._status_after_validation(tr)
        tr.status = decision.status
        self._audit_records.append(self._audit(decision_type="track_created", track=tr, decision=tr.status.value, confidence=decision.confidence, reasons=decision.reasons))
        return tr

    def _status_after_validation(self, track: TrackState) -> TrackValidationDecision:
        cfg = self.config.track_lifecycle
        if not track.observations:
            return TrackValidationDecision(TrackLifecycleStatus.REJECTED, False, 0.0, ("track_has_no_observations",), RejectionReason.TOO_FEW_FRAMES)
        if track.frame_count < cfg.min_confirmed_frames:
            return TrackValidationDecision(TrackLifecycleStatus.CANDIDATE, False, track.average_confidence, (f"frame_count:{track.frame_count}<{cfg.min_confirmed_frames}",), RejectionReason.TOO_FEW_FRAMES)
        if track.average_confidence < cfg.min_average_confidence:
            return TrackValidationDecision(TrackLifecycleStatus.REJECTED, False, track.average_confidence, (f"avg_confidence:{track.average_confidence:.3f}<{cfg.min_average_confidence:.3f}",), RejectionReason.LOW_CONFIDENCE)
        if track.duration_seconds < cfg.min_confirmed_duration_seconds:
            return TrackValidationDecision(TrackLifecycleStatus.CANDIDATE, False, track.average_confidence, (f"duration:{track.duration_seconds:.3f}<{cfg.min_confirmed_duration_seconds:.3f}",), RejectionReason.TOO_FEW_FRAMES)
        stable = is_stable_trajectory(track.trajectory, min_points=cfg.min_confirmed_frames, min_total_distance=cfg.min_total_motion_px, min_average_confidence=cfg.min_average_confidence, max_frame_gap=cfg.max_frame_gap)
        stationary = _stationary_track_is_stable(track)
        if not stable and not stationary:
            return TrackValidationDecision(TrackLifecycleStatus.CANDIDATE, False, track.average_confidence, ("trajectory_not_stable_enough", f"distance:{trajectory_distance(track.trajectory):.2f}px"), RejectionReason.TOO_FEW_FRAMES)
        reason = "confirmed_track_quality_passed" if stable else "confirmed_stationary_track_quality_passed"
        return TrackValidationDecision(TrackLifecycleStatus.CONFIRMED, True, min(1.0, max(0.0, track.average_confidence)), (reason,))

    def _mark_missing_and_terminate(self, *, camera_id: str, frame_index: int, timestamp: datetime) -> None:
        cfg = self.config.track_lifecycle
        tracks = self._store.camera_tracks(camera_id)
        delete: list[str] = []
        for tid, tr in tracks.items():
            last = tr.last_observation
            if last is None:
                tr.status = TrackLifecycleStatus.REJECTED; tr.rejected_reason = RejectionReason.TOO_FEW_FRAMES; delete.append(tid); continue
            missing = frame_index - last.frame_index
            age = max(0.0, (timestamp - last.timestamp).total_seconds())
            if missing > cfg.max_missing_frames or age > cfg.track_ttl_seconds:
                if tr.status == TrackLifecycleStatus.CONFIRMED:
                    tr.status = TrackLifecycleStatus.TERMINATED; self._terminated_tracks.append(tr)
                    self._audit_records.append(self._audit(decision_type="track_terminated", track=tr, decision=TrackLifecycleStatus.TERMINATED.value, confidence=tr.average_confidence, reasons=(f"missing_frames:{missing}", f"age_seconds:{age:.2f}")))
                else:
                    tr.status = TrackLifecycleStatus.REJECTED; tr.rejected_reason = RejectionReason.TOO_FEW_FRAMES
                    self._audit_records.append(self._audit(decision_type="track_rejected", track=tr, decision=TrackLifecycleStatus.REJECTED.value, confidence=tr.average_confidence, reasons=("candidate_expired_before_confirmation",)))
                delete.append(tid)
            elif missing > 0 and tr.status == TrackLifecycleStatus.CONFIRMED:
                tr.status = TrackLifecycleStatus.LOST
        for tid in delete:
            tracks.pop(tid, None)

    def _rejected_detection_record(self, d: DetectionCandidate, reason: RejectionReason, message: str) -> dict[str, Any]:
        rec = {"detection_id": d.detection_id, "store_id": d.store_id, "camera_id": d.camera_id, "frame_index": d.frame_index, "timestamp": d.timestamp.isoformat(), "reason": reason.value, "message": message, "confidence": d.confidence, "bbox": [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2]}
        self._audit_records.append(ProductionIdentityAuditRecord("detection_rejected", d.store_id, d.camera_id, None, None, None, d.timestamp, reason.value, d.confidence, (message,), {"detection_id": d.detection_id}))
        return rec

    @staticmethod
    def _audit(*, decision_type: str, track: TrackState, decision: str, confidence: float, reasons: tuple[str, ...]) -> ProductionIdentityAuditRecord:
        return ProductionIdentityAuditRecord(decision_type, track.store_id, track.camera_id, track.track_id, None, None, track.last_seen or track.updated_at, decision, confidence, reasons, {"frame_count": track.frame_count, "duration_seconds": track.duration_seconds, "average_confidence": track.average_confidence})


def _observation_from_detection(d: DetectionCandidate) -> TrackObservation:
    return TrackObservation(d.detection_id, d.frame_index, d.timestamp, d.bbox, d.confidence, d.camera_id, d.embedding, dict(d.metadata))


def _to_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _embedding_similarity(a: Sequence[float] | None, b: Sequence[float] | None) -> float | None:
    if not a or not b or len(a) != len(b):
        return None
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = sqrt(sum(float(x) * float(x) for x in a))
    nb = sqrt(sum(float(y) * float(y) for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return None
    return max(0.0, min(1.0, (dot / (na * nb) + 1.0) / 2.0))


def _stationary_track_is_stable(track: TrackState) -> bool:
    if track.frame_count < 3 or len(track.observations) < 3:
        return False
    ious = []
    for prev, cur in zip(track.observations[:-1], track.observations[1:]):
        ious.append(prev.bbox.iou(cur.bbox))
    return bool(ious) and (sum(ious) / len(ious)) >= 0.80
