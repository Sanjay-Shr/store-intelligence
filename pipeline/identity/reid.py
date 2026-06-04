"""
Production re-identification utilities for Store Intelligence.

This module provides model-agnostic identity matching primitives used by the
production cross-camera session registry. It supports two modes:

1. Embedding-based matching:
   A detector/re-ID model can attach a person embedding to DetectionCandidate or
   TrackObservation. This module compares embeddings with cosine similarity.

2. Fallback signature matching:
   When embeddings are unavailable, this module can compare lightweight visual
   signatures stored in metadata. This fallback is intentionally weak and must be
   combined with camera topology, timing, and track-quality checks. It should not
   be treated as biometric identity.

Production safety principles:
    - Never merge two ENTRY anchors only because they are visually similar.
    - Never merge if the top two candidates are too close in score.
    - Never merge if camera topology says the handoff is implausible.
    - Prefer returning AMBIGUOUS over a risky identity merge.
    - Preserve audit reasons for every identity decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import sqrt
from typing import Any, Iterable, Sequence

from pipeline.identity.camera_topology import HandoffDecision, TopologyRegistry
from pipeline.identity.config import ProductionIdentityConfig
from pipeline.identity.types import (
    IdentityCandidate,
    IdentityLinkDecision,
    IdentityLinkResult,
    IdentitySession,
    TrackState,
)


@dataclass(frozen=True, slots=True)
class ReIdSignature:
    """Lightweight visual signature for fallback matching."""

    embedding: tuple[float, ...] | None = None
    color_histogram: tuple[float, ...] | None = None
    bbox_aspect_ratio: float | None = None
    height_bucket: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ReIdScore:
    """Detailed score from a re-identification comparison."""

    score: float
    embedding_similarity: float | None = None
    fallback_similarity: float | None = None
    topology_score: float | None = None
    time_score: float | None = None
    reasons: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


class ReIdMatcher:
    """Production-safe person re-identification matcher."""

    def __init__(self, config: ProductionIdentityConfig | None = None, topology_registry: TopologyRegistry | None = None) -> None:
        self.config = config or ProductionIdentityConfig()
        self.topology_registry = topology_registry or TopologyRegistry()

    def build_signature_from_track(self, track: TrackState) -> ReIdSignature:
        """Build the best available signature from a track."""
        embedding = self._latest_embedding(track)
        color_hist = self._metadata_histogram(track)
        aspect_ratio = None
        height_bucket = None
        latest_box = track.latest_bbox
        if latest_box is not None:
            aspect_ratio = latest_box.aspect_ratio()
            height_bucket = int(max(0, latest_box.height) // 20)
        return ReIdSignature(
            embedding=embedding,
            color_histogram=color_hist,
            bbox_aspect_ratio=aspect_ratio,
            height_bucket=height_bucket,
            metadata={"track_id": track.track_id, "camera_id": track.camera_id},
        )

    def build_signature_from_session(self, session: IdentitySession) -> ReIdSignature:
        """Build a signature from a global identity session."""
        return ReIdSignature(
            embedding=session.embedding,
            color_histogram=_tuple_or_none(session.metadata.get("color_histogram")),
            bbox_aspect_ratio=_float_or_none(session.metadata.get("bbox_aspect_ratio")),
            height_bucket=_int_or_none(session.metadata.get("height_bucket")),
            metadata={"visitor_id": session.visitor_id, "session_id": session.session_id},
        )

    def compare_signatures(self, query: ReIdSignature, candidate: ReIdSignature) -> ReIdScore:
        """Compare two signatures without topology/time context."""
        reasons: list[str] = []
        embedding_similarity = None
        fallback_similarity = None

        if query.embedding is not None and candidate.embedding is not None:
            embedding_similarity = cosine_similarity(query.embedding, candidate.embedding)
            reasons.append(f"embedding_similarity:{embedding_similarity:.4f}")

        fallback_parts: list[float] = []
        if query.color_histogram is not None and candidate.color_histogram is not None:
            hist_sim = histogram_intersection_similarity(query.color_histogram, candidate.color_histogram)
            fallback_parts.append(hist_sim)
            reasons.append(f"color_histogram_similarity:{hist_sim:.4f}")

        if query.bbox_aspect_ratio is not None and candidate.bbox_aspect_ratio is not None:
            ar_sim = numeric_similarity(query.bbox_aspect_ratio, candidate.bbox_aspect_ratio, tolerance=0.8)
            fallback_parts.append(ar_sim)
            reasons.append(f"aspect_ratio_similarity:{ar_sim:.4f}")

        if query.height_bucket is not None and candidate.height_bucket is not None:
            bucket_gap = abs(query.height_bucket - candidate.height_bucket)
            height_sim = max(0.0, 1.0 - (bucket_gap / 5.0))
            fallback_parts.append(height_sim)
            reasons.append(f"height_bucket_similarity:{height_sim:.4f}")

        if fallback_parts:
            fallback_similarity = sum(fallback_parts) / len(fallback_parts)

        if embedding_similarity is not None:
            score = embedding_similarity
            if fallback_similarity is not None:
                score = (0.85 * embedding_similarity) + (0.15 * fallback_similarity)
        elif fallback_similarity is not None and self.config.reid.fallback_signature_enabled:
            score = fallback_similarity * self.config.reid.fallback_signature_weight
            reasons.append("fallback_signature_weighted_low_authority")
        else:
            score = 0.0
            reasons.append("no_reid_signal_available")

        return ReIdScore(score=max(0.0, min(1.0, score)), embedding_similarity=embedding_similarity, fallback_similarity=fallback_similarity, reasons=tuple(reasons))

    def score_session_candidate(
        self,
        *,
        query_track: TrackState,
        candidate_session: IdentitySession,
        current_timestamp: datetime,
        require_topology: bool = True,
    ) -> IdentityCandidate:
        """Score one existing session as a possible match for a query track."""
        current_timestamp = _to_utc(current_timestamp)
        transition_seconds = max(0.0, (current_timestamp - _to_utc(candidate_session.last_seen)).total_seconds())

        query_sig = self.build_signature_from_track(query_track)
        candidate_sig = self.build_signature_from_session(candidate_session)
        reid_score = self.compare_signatures(query_sig, candidate_sig)

        handoff = self.topology_registry.can_handoff(
            store_id=query_track.store_id,
            from_camera_id=candidate_session.last_camera_id,
            to_camera_id=query_track.camera_id,
            last_seen=candidate_session.last_seen,
            current_seen=current_timestamp,
            require_configured_edge=require_topology,
        )

        time_score = time_decay_score(transition_seconds, self.config.cross_camera.max_handoff_seconds)
        topology_score = handoff.score if handoff.allowed else 0.0

        reasons = list(reid_score.reasons)
        reasons.extend(handoff.reasons)
        reasons.append(f"transition_seconds:{transition_seconds:.2f}")
        reasons.append(f"time_score:{time_score:.4f}")
        reasons.append(f"topology_score:{topology_score:.4f}")

        if require_topology and not handoff.allowed:
            final_score = 0.0
            reasons.append("rejected_by_topology")
        else:
            # Conservative blend. Topology/time can boost or block; visual signal remains important.
            visual_component = reid_score.score
            if visual_component <= 0 and self.config.cross_camera.allow_geometry_only_linking:
                if transition_seconds <= self.config.cross_camera.geometry_only_max_handoff_seconds and topology_score > 0:
                    visual_component = 0.35
                    reasons.append("geometry_only_low_authority_signal")
            final_score = (0.55 * visual_component) + (0.30 * topology_score) + (0.15 * time_score)

        return IdentityCandidate(
            visitor_id=candidate_session.visitor_id,
            session_id=candidate_session.session_id,
            store_id=candidate_session.store_id,
            last_seen=candidate_session.last_seen,
            last_camera_id=candidate_session.last_camera_id,
            score=max(0.0, min(1.0, final_score)),
            reasons=tuple(reasons),
            embedding_similarity=reid_score.embedding_similarity,
            transition_seconds=transition_seconds,
            metadata={
                "reid_score": reid_score.score,
                "fallback_similarity": reid_score.fallback_similarity,
                "topology_allowed": handoff.allowed,
                "topology_score": topology_score,
                "handoff": _handoff_to_dict(handoff),
            },
        )

    def choose_identity(
        self,
        *,
        query_track: TrackState,
        candidate_sessions: Iterable[IdentitySession],
        current_timestamp: datetime,
        query_has_entry_anchor: bool = False,
        require_topology: bool = True,
    ) -> IdentityLinkResult:
        """
        Choose identity for a query track.

        If query_has_entry_anchor=True, the caller is telling us this track is
        already an entry anchor. Production safety rule: never merge two entry
        anchors because that can collapse real group members.
        """
        if query_has_entry_anchor and self.config.cross_camera.never_merge_two_entry_anchors:
            return IdentityLinkResult(
                decision=IdentityLinkDecision.NEW_VISITOR,
                visitor_id=None,
                session_id=None,
                confidence=1.0,
                score=0.0,
                reasons=("query_track_has_own_entry_anchor_never_merge",),
            )

        scored = [
            self.score_session_candidate(
                query_track=query_track,
                candidate_session=session,
                current_timestamp=current_timestamp,
                require_topology=require_topology,
            )
            for session in candidate_sessions
            if session.store_id == query_track.store_id
        ]
        scored.sort(key=lambda c: c.score, reverse=True)

        if not scored:
            return IdentityLinkResult(
                decision=IdentityLinkDecision.NO_CANDIDATE,
                visitor_id=None,
                session_id=None,
                confidence=0.0,
                score=0.0,
                reasons=("no_candidate_sessions",),
            )

        best = scored[0]
        second = scored[1] if len(scored) > 1 else None

        if best.score < self.config.cross_camera.min_same_visitor_score:
            return IdentityLinkResult(
                decision=IdentityLinkDecision.NEW_VISITOR,
                visitor_id=None,
                session_id=None,
                confidence=1.0 - best.score,
                score=best.score,
                reasons=("best_score_below_same_visitor_threshold", *best.reasons),
                candidate=best,
                metadata={"top_candidates": [_candidate_to_dict(c) for c in scored[:3]]},
            )

        if second is not None:
            gap = best.score - second.score
            if gap < self.config.cross_camera.max_ambiguous_candidate_gap:
                return IdentityLinkResult(
                    decision=IdentityLinkDecision.AMBIGUOUS,
                    visitor_id=None,
                    session_id=None,
                    confidence=gap,
                    score=best.score,
                    reasons=("top_candidates_too_close", f"score_gap:{gap:.4f}", *best.reasons),
                    candidate=best,
                    metadata={"top_candidates": [_candidate_to_dict(c) for c in scored[:5]]},
                )

        return IdentityLinkResult(
            decision=IdentityLinkDecision.SAME_VISITOR,
            visitor_id=best.visitor_id,
            session_id=best.session_id,
            confidence=best.score,
            score=best.score,
            reasons=("same_visitor_match_accepted", *best.reasons),
            candidate=best,
            metadata={"top_candidates": [_candidate_to_dict(c) for c in scored[:3]]},
        )

    @staticmethod
    def _latest_embedding(track: TrackState) -> tuple[float, ...] | None:
        for observation in reversed(track.observations):
            if observation.embedding:
                return tuple(float(x) for x in observation.embedding)
        return None

    @staticmethod
    def _metadata_histogram(track: TrackState) -> tuple[float, ...] | None:
        for observation in reversed(track.observations):
            value = observation.metadata.get("color_histogram")
            hist = _tuple_or_none(value)
            if hist:
                return hist
        value = track.metadata.get("color_histogram")
        return _tuple_or_none(value)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity normalized to 0..1 for non-zero vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    norm_a = sqrt(sum(float(x) * float(x) for x in a))
    norm_b = sqrt(sum(float(y) * float(y) for y in b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    raw = dot / (norm_a * norm_b)
    return max(0.0, min(1.0, (raw + 1.0) / 2.0))


def histogram_intersection_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Histogram intersection similarity in 0..1."""
    if len(a) != len(b) or not a:
        return 0.0
    sum_a = sum(max(0.0, float(x)) for x in a)
    sum_b = sum(max(0.0, float(x)) for x in b)
    if sum_a <= 1e-12 or sum_b <= 1e-12:
        return 0.0
    norm_a = [max(0.0, float(x)) / sum_a for x in a]
    norm_b = [max(0.0, float(x)) / sum_b for x in b]
    return max(0.0, min(1.0, sum(min(x, y) for x, y in zip(norm_a, norm_b))))


def numeric_similarity(a: float, b: float, *, tolerance: float) -> float:
    """Similarity for scalar features."""
    if tolerance <= 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - (abs(float(a) - float(b)) / tolerance)))


def time_decay_score(seconds: float, max_seconds: float) -> float:
    """Higher score for shorter plausible transitions."""
    if seconds < 0 or max_seconds <= 0 or seconds > max_seconds:
        return 0.0
    return max(0.0, min(1.0, 1.0 - (seconds / max_seconds)))


def update_embedding_ema(existing: Sequence[float] | None, new: Sequence[float] | None, *, alpha: float) -> tuple[float, ...] | None:
    """Exponential moving average update for embeddings."""
    if new is None:
        return tuple(existing) if existing is not None else None
    if existing is None:
        return tuple(float(x) for x in new)
    if len(existing) != len(new):
        return tuple(float(x) for x in new)
    alpha = max(0.0, min(1.0, alpha))
    return tuple((1.0 - alpha) * float(old) + alpha * float(cur) for old, cur in zip(existing, new))


def _tuple_or_none(value: Any) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        try:
            return tuple(float(x) for x in value)
        except Exception:
            return None
    return None


def _float_or_none(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except Exception:
        return None


def _int_or_none(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except Exception:
        return None


def _to_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _candidate_to_dict(candidate: IdentityCandidate) -> dict[str, Any]:
    return {
        "visitor_id": candidate.visitor_id,
        "session_id": candidate.session_id,
        "store_id": candidate.store_id,
        "last_seen": candidate.last_seen.isoformat(),
        "last_camera_id": candidate.last_camera_id,
        "score": candidate.score,
        "embedding_similarity": candidate.embedding_similarity,
        "transition_seconds": candidate.transition_seconds,
        "reasons": list(candidate.reasons),
        "metadata": candidate.metadata,
    }


def _handoff_to_dict(handoff: HandoffDecision) -> dict[str, Any]:
    return {
        "allowed": handoff.allowed,
        "score": handoff.score,
        "from_camera_id": handoff.from_camera_id,
        "to_camera_id": handoff.to_camera_id,
        "transition_seconds": handoff.transition_seconds,
        "reasons": list(handoff.reasons),
    }
