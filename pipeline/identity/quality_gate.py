"""
Production event quality gate for Store Intelligence identity tracking.

This module validates EventEvidence objects before they are converted into API
JSON events or used for business metrics. The quality gate is intentionally
strict because wrong visitor counts are worse than missing low-confidence events
in production analytics.

Responsibilities:
    - enforce required identity fields,
    - enforce confidence thresholds,
    - enforce event-specific evidence rules,
    - prevent low-confidence diagnostics from affecting business metrics,
    - validate staff exclusion metadata,
    - validate schema-compatible event conversion,
    - emit auditable pass/warn/fail decisions.

Production principles:
    - ENTRY/EXIT must have line evidence.
    - ZONE_DWELL must have positive dwell duration and zone evidence.
    - BILLING_QUEUE_* must have queue evidence and billing/queue zone context.
    - Events with UNKNOWN visitor/session are never business-metric eligible.
    - Staff events can be retained for audit but excluded from customer metrics.
    - Low-confidence diagnostics are allowed only if marked diagnostic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from pipeline.identity.config import ProductionIdentityConfig
from pipeline.identity.types import (
    EventEvidence,
    EventQualityDecision,
    EventQualityStatus,
    ProductionEventType,
    ProductionIdentityAuditRecord,
    RejectionReason,
)


@dataclass(frozen=True, slots=True)
class QualityGateResult:
    """Quality-gate result for a batch of events."""

    accepted: tuple[EventEvidence, ...]
    diagnostics: tuple[EventEvidence, ...]
    rejected: tuple[tuple[EventEvidence, EventQualityDecision], ...]
    decisions: tuple[tuple[EventEvidence, EventQualityDecision], ...]
    audit_records: tuple[ProductionIdentityAuditRecord, ...]

    @property
    def accepted_count(self) -> int:
        return len(self.accepted)

    @property
    def diagnostic_count(self) -> int:
        return len(self.diagnostics)

    @property
    def rejected_count(self) -> int:
        return len(self.rejected)


class EventQualityGate:
    """Production event quality gate."""

    def __init__(self, config: ProductionIdentityConfig | None = None) -> None:
        self.config = config or ProductionIdentityConfig()
        self._audit_records: list[ProductionIdentityAuditRecord] = []

    def evaluate(self, event: EventEvidence) -> EventQualityDecision:
        """Evaluate one event evidence object."""
        reasons: list[str] = []
        metadata: dict[str, Any] = {}

        identity_decision = self._validate_identity_fields(event)
        if identity_decision is not None:
            return identity_decision

        if event.confidence < self.config.event_quality.min_event_confidence:
            if self.config.event_quality.allow_low_confidence_diagnostics:
                reasons.append(
                    f"low_confidence_diagnostic:{event.confidence:.4f}<"
                    f"{self.config.event_quality.min_event_confidence:.4f}"
                )
                metadata["diagnostic"] = True
                metadata["business_metric_eligible"] = False
                decision = EventQualityDecision(
                    status=EventQualityStatus.WARN,
                    allowed=True,
                    confidence=event.confidence,
                    reasons=tuple(reasons),
                    metadata=metadata,
                )
                self._audit_records.append(self._audit(event, decision))
                return decision
            decision = EventQualityDecision(
                status=EventQualityStatus.FAIL,
                allowed=False,
                confidence=event.confidence,
                reasons=(f"event_confidence_below_threshold:{event.confidence:.4f}",),
                rejection_reason=RejectionReason.LOW_CONFIDENCE,
            )
            self._audit_records.append(self._audit(event, decision))
            return decision

        event_specific = self._validate_event_specific_evidence(event)
        if event_specific is not None:
            self._audit_records.append(self._audit(event, event_specific))
            return event_specific

        if self.config.event_quality.require_evidence_metadata and not event.reasons:
            decision = EventQualityDecision(
                status=EventQualityStatus.FAIL,
                allowed=False,
                confidence=event.confidence,
                reasons=("missing_evidence_reasons",),
                rejection_reason=RejectionReason.QUALITY_GATE_FAILED,
            )
            self._audit_records.append(self._audit(event, decision))
            return decision

        metadata_size = self._metadata_size(event.metadata)
        if metadata_size > self.config.event_quality.max_metadata_bytes:
            decision = EventQualityDecision(
                status=EventQualityStatus.FAIL,
                allowed=False,
                confidence=event.confidence,
                reasons=(f"metadata_too_large:{metadata_size}>{self.config.event_quality.max_metadata_bytes}",),
                rejection_reason=RejectionReason.QUALITY_GATE_FAILED,
            )
            self._audit_records.append(self._audit(event, decision))
            return decision

        business_metric_eligible = self._is_business_metric_eligible(event)
        status = EventQualityStatus.PASS
        if not business_metric_eligible:
            status = EventQualityStatus.WARN
            reasons.append("allowed_for_audit_but_not_business_metrics")

        decision = EventQualityDecision(
            status=status,
            allowed=True,
            confidence=event.confidence,
            reasons=tuple(reasons or ["quality_gate_passed"]),
            metadata={"business_metric_eligible": business_metric_eligible},
        )
        self._audit_records.append(self._audit(event, decision))
        return decision

    def evaluate_batch(self, events: Iterable[EventEvidence]) -> QualityGateResult:
        """Evaluate a batch of events."""
        accepted: list[EventEvidence] = []
        diagnostics: list[EventEvidence] = []
        rejected: list[tuple[EventEvidence, EventQualityDecision]] = []
        decisions: list[tuple[EventEvidence, EventQualityDecision]] = []

        for event in events:
            decision = self.evaluate(event)
            decisions.append((event, decision))
            if decision.allowed:
                if decision.status == EventQualityStatus.WARN and not decision.metadata.get("business_metric_eligible", True):
                    diagnostics.append(event)
                else:
                    accepted.append(event)
            else:
                rejected.append((event, decision))

        return QualityGateResult(
            accepted=tuple(accepted),
            diagnostics=tuple(diagnostics),
            rejected=tuple(rejected),
            decisions=tuple(decisions),
            audit_records=tuple(self._audit_records[-1000:]),
        )

    def to_api_events(self, events: Iterable[EventEvidence], *, event_id_prefix: str = "EVT") -> list[dict[str, Any]]:
        """
        Convert quality-approved events to API event dictionaries.

        This method evaluates events and only converts allowed events. Rejected
        events are intentionally omitted.
        """
        result = self.evaluate_batch(events)
        api_events: list[dict[str, Any]] = []
        for index, event in enumerate((*result.accepted, *result.diagnostics), start=1):
            event_id = f"{event_id_prefix}_{index:012d}"
            payload = event.to_api_event(event_id=event_id)
            if event in result.diagnostics:
                payload.setdefault("metadata", {})["diagnostic_only"] = True
                payload["metadata"]["business_metric_eligible"] = False
            api_events.append(payload)
        return api_events

    def get_audit_records(self) -> tuple[ProductionIdentityAuditRecord, ...]:
        return tuple(self._audit_records)

    def _validate_identity_fields(self, event: EventEvidence) -> EventQualityDecision | None:
        if self.config.event_quality.fail_on_missing_store_id and not event.store_id:
            return self._fail(event, "missing_store_id", RejectionReason.QUALITY_GATE_FAILED)
        if self.config.event_quality.fail_on_missing_camera_id and not event.camera_id:
            return self._fail(event, "missing_camera_id", RejectionReason.QUALITY_GATE_FAILED)
        if self.config.event_quality.fail_on_missing_visitor_id and (not event.visitor_id or event.visitor_id == "UNKNOWN_VISITOR"):
            return self._fail(event, "missing_or_unknown_visitor_id", RejectionReason.NO_ENTRY_ANCHOR)
        if self.config.event_quality.fail_on_missing_session_id and (not event.session_id or event.session_id == "UNKNOWN_SESSION"):
            return self._fail(event, "missing_or_unknown_session_id", RejectionReason.NO_ENTRY_ANCHOR)
        return None

    def _validate_event_specific_evidence(self, event: EventEvidence) -> EventQualityDecision | None:
        event_type = event.event_type

        if event_type in {ProductionEventType.ENTRY, ProductionEventType.EXIT, ProductionEventType.REENTRY}:
            if not event.line_id:
                return self._fail(event, f"{event_type.value}_missing_line_id", RejectionReason.AMBIGUOUS_LINE_CROSSING)
            if not any("line" in reason.lower() or "cross" in reason.lower() for reason in event.reasons):
                return self._fail(event, f"{event_type.value}_missing_line_crossing_reason", RejectionReason.AMBIGUOUS_LINE_CROSSING)

        if event_type in {ProductionEventType.ZONE_ENTER, ProductionEventType.ZONE_EXIT, ProductionEventType.ZONE_DWELL}:
            if not event.zone_id:
                return self._fail(event, f"{event_type.value}_missing_zone_id", RejectionReason.QUALITY_GATE_FAILED)

        if event_type == ProductionEventType.ZONE_DWELL:
            if event.dwell_ms is None or event.dwell_ms <= 0:
                return self._fail(event, "ZONE_DWELL_missing_positive_dwell_ms", RejectionReason.QUALITY_GATE_FAILED)
            if event.dwell_ms < int(self.config.zone_dwell.min_dwell_seconds * 1000):
                return self._fail(event, "ZONE_DWELL_below_min_dwell_threshold", RejectionReason.QUALITY_GATE_FAILED)

        if event_type in {ProductionEventType.BILLING_QUEUE_JOIN, ProductionEventType.BILLING_QUEUE_ABANDON}:
            if not event.zone_id:
                return self._fail(event, f"{event_type.value}_missing_billing_zone_id", RejectionReason.QUALITY_GATE_FAILED)
            if event.queue_depth is None:
                return self._fail(event, f"{event_type.value}_missing_queue_depth", RejectionReason.QUALITY_GATE_FAILED)
            if event.queue_depth < self.config.billing_queue.min_queue_depth_for_join:
                return self._fail(event, f"{event_type.value}_queue_depth_below_threshold", RejectionReason.QUALITY_GATE_FAILED)
            if event.queue_depth > self.config.billing_queue.max_queue_depth_reasonable:
                return self._fail(event, f"{event_type.value}_queue_depth_unreasonable", RejectionReason.QUALITY_GATE_FAILED)

        return None

    def _is_business_metric_eligible(self, event: EventEvidence) -> bool:
        if event.is_staff:
            return False
        if event.confidence < self.config.event_quality.min_business_metric_confidence:
            return False
        if event.metadata.get("diagnostic_only") is True:
            return False
        if event.metadata.get("business_metric_eligible") is False:
            return False
        if event.metadata.get("assignment_decision") in {"AMBIGUOUS", "REJECTED", "NO_CANDIDATE"}:
            return False
        return True

    def _fail(self, event: EventEvidence, reason: str, rejection_reason: RejectionReason) -> EventQualityDecision:
        decision = EventQualityDecision(
            status=EventQualityStatus.FAIL,
            allowed=False,
            confidence=event.confidence,
            reasons=(reason,),
            rejection_reason=rejection_reason,
            metadata={"business_metric_eligible": False},
        )
        self._audit_records.append(self._audit(event, decision))
        return decision

    @staticmethod
    def _metadata_size(metadata: Mapping[str, Any]) -> int:
        try:
            return len(json.dumps(metadata, ensure_ascii=False, default=str).encode("utf-8"))
        except Exception:
            return 10**9

    @staticmethod
    def _audit(event: EventEvidence, decision: EventQualityDecision) -> ProductionIdentityAuditRecord:
        return ProductionIdentityAuditRecord(
            decision_type="event_quality_gate",
            store_id=event.store_id,
            camera_id=event.camera_id,
            track_id=event.track_id,
            visitor_id=event.visitor_id,
            session_id=event.session_id,
            timestamp=_to_utc(event.timestamp),
            decision=decision.status.value,
            confidence=decision.confidence,
            reasons=decision.reasons,
            metadata={
                "event_type": event.event_type.value,
                "allowed": decision.allowed,
                "rejection_reason": decision.rejection_reason.value if decision.rejection_reason else None,
                **decision.metadata,
            },
        )


def _to_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)
