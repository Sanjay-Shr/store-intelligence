"""
Funnel service for the Store Intelligence API.

Hackathon requirements implemented here for GET /stores/{store_id}/funnel:
    - Computes the conversion funnel:
        Entry -> Zone Visit -> Billing Queue -> Purchase
    - Excludes staff from all customer funnel metrics.
    - Handles re-entry without double-counting the same visitor as a new visitor.
    - Uses session-aware logic through session_id when available.
    - Falls back to visitor-scoped sessions when session_id is absent.
    - Correlates purchase stage to POS transactions using the same 5-minute
      billing-window rule used by the metrics service.
    - Computes drop-off counts and percentages at each stage.
    - Handles empty stores, zero purchases, all-staff events, and missing POS data
      without divide-by-zero errors.

Business interpretation:
    The funnel answers: where do customers drop between entering the store,
    engaging with zones, reaching billing, and completing purchase?
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import and_, func, or_, select
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import settings
from app.errors import DatabaseUnavailableError
from app.logging_config import get_logger
from app.models import EventRecord, EventType, POSTransaction
from app.schemas import FunnelStage, StoreFunnelResponse, datetime_to_z

logger = get_logger(__name__)


BILLING_EVENT_TYPES = {
    EventType.BILLING_QUEUE_JOIN.value,
    EventType.BILLING_QUEUE_ABANDON.value,
}

ZONE_VISIT_EVENT_TYPES = {
    EventType.ZONE_ENTER.value,
    EventType.ZONE_DWELL.value,
    EventType.BILLING_QUEUE_JOIN.value,
    EventType.BILLING_QUEUE_ABANDON.value,
}

ENTRY_EVENT_TYPES = {
    EventType.ENTRY.value,
    EventType.REENTRY.value,
}

BILLING_ZONE_HINTS = ("BILL", "CHECKOUT", "COUNTER", "POS", "QUEUE", "CASH")


@dataclass(slots=True)
class FunnelWindow:
    """Optional time window for funnel computation."""

    start: datetime | None = None
    end: datetime | None = None

    def apply_event_conditions(self, conditions: list[Any]) -> list[Any]:
        if self.start is not None:
            conditions.append(EventRecord.timestamp >= self.start)
        if self.end is not None:
            conditions.append(EventRecord.timestamp <= self.end)
        return conditions

    def apply_pos_conditions(self, conditions: list[Any]) -> list[Any]:
        if self.start is not None:
            conditions.append(POSTransaction.timestamp >= self.start)
        if self.end is not None:
            conditions.append(POSTransaction.timestamp <= self.end)
        return conditions


@dataclass(slots=True)
class SessionFunnelState:
    """Aggregated funnel state for one customer session."""

    session_id: str
    visitor_id: str
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    has_entry: bool = False
    has_reentry: bool = False
    has_zone_visit: bool = False
    has_billing_queue: bool = False
    has_purchase: bool = False
    billing_event_times: list[datetime] = field(default_factory=list)
    billing_event_ids: list[str] = field(default_factory=list)
    event_ids: list[str] = field(default_factory=list)

    def add_event(self, event: EventRecord) -> None:
        """Update session state from one event."""
        event_time = normalize_datetime(event.timestamp)
        if event_time is not None:
            if self.first_seen is None or event_time < self.first_seen:
                self.first_seen = event_time
            if self.last_seen is None or event_time > self.last_seen:
                self.last_seen = event_time

        self.event_ids.append(event.event_id)

        if event.event_type == EventType.ENTRY.value:
            self.has_entry = True
        elif event.event_type == EventType.REENTRY.value:
            self.has_entry = True
            self.has_reentry = True

        if event.event_type in ZONE_VISIT_EVENT_TYPES and event.zone_id:
            self.has_zone_visit = True

        if is_billing_presence_event(event):
            self.has_zone_visit = True
            self.has_billing_queue = True
            if event_time is not None:
                self.billing_event_times.append(event_time)
            self.billing_event_ids.append(event.event_id)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def normalize_datetime(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def normalize_window(start: datetime | None, end: datetime | None) -> FunnelWindow:
    return FunnelWindow(start=normalize_datetime(start), end=normalize_datetime(end))


def _base_customer_conditions(store_id: str, window: FunnelWindow | None = None) -> list[Any]:
    conditions: list[Any] = [
        EventRecord.store_id == store_id,
        EventRecord.is_staff.is_(False),
    ]
    if window is not None:
        conditions = window.apply_event_conditions(conditions)
    return conditions


def zone_looks_like_billing(zone_id: str | None) -> bool:
    if not zone_id:
        return False
    upper = zone_id.upper()
    return any(hint in upper for hint in BILLING_ZONE_HINTS)


def is_billing_presence_event(event: EventRecord) -> bool:
    """
    Return True if an event indicates billing or checkout presence.

    This supports both explicit event types and layout-derived zone names.
    """
    if event.event_type in BILLING_EVENT_TYPES:
        return True
    if zone_looks_like_billing(event.zone_id):
        return True
    if zone_looks_like_billing(event.sku_zone):
        return True
    return False


def effective_session_id(event: EventRecord) -> str:
    """
    Return session ID used by funnel logic.

    The detection pipeline should emit metadata.session_id where possible. If it
    is absent, use a visitor-scoped session so re-entry does not inflate unique
    customer count for the funnel.
    """
    if event.session_id:
        return str(event.session_id)
    return f"{event.store_id}:{event.visitor_id}"


def load_customer_events(
    *,
    db: Session,
    store_id: str,
    window: FunnelWindow | None = None,
) -> list[EventRecord]:
    """Load all non-staff events needed for funnel computation."""
    conditions = _base_customer_conditions(store_id, window)
    return list(
        db.execute(
            select(EventRecord)
            .where(and_(*conditions))
            .order_by(EventRecord.timestamp.asc(), EventRecord.id.asc())
        ).scalars().all()
    )


def load_pos_transactions(
    *,
    db: Session,
    store_id: str,
    window: FunnelWindow | None = None,
) -> list[POSTransaction]:
    """Load POS transactions for purchase correlation."""
    conditions: list[Any] = [POSTransaction.store_id == store_id]
    if window is not None:
        conditions = window.apply_pos_conditions(conditions)

    return list(
        db.execute(
            select(POSTransaction)
            .where(and_(*conditions))
            .order_by(POSTransaction.timestamp.asc(), POSTransaction.id.asc())
        ).scalars().all()
    )


def build_session_states(events: list[EventRecord]) -> dict[str, SessionFunnelState]:
    """Aggregate events into session-level funnel states."""
    sessions: dict[str, SessionFunnelState] = {}

    for event in events:
        session_id = effective_session_id(event)
        state = sessions.get(session_id)
        if state is None:
            state = SessionFunnelState(
                session_id=session_id,
                visitor_id=event.visitor_id,
            )
            sessions[session_id] = state
        state.add_event(event)

    return sessions


def correlate_purchases_to_sessions(
    *,
    sessions: dict[str, SessionFunnelState],
    transactions: list[POSTransaction],
) -> None:
    """
    Mark sessions as purchased using POS correlation.

    POS rows do not carry visitor identity, so purchase is associated to sessions
    that had billing presence within the configured window before transaction.
    A transaction can mark the closest eligible session as purchased to avoid
    unrealistically assigning one receipt to every queued visitor.
    """
    if not sessions or not transactions:
        return

    correlation_delta = timedelta(minutes=settings.pos_correlation_window_minutes)

    for transaction in transactions:
        tx_time = normalize_datetime(transaction.timestamp)
        if tx_time is None:
            continue

        eligible: list[tuple[float, SessionFunnelState]] = []
        window_start = tx_time - correlation_delta

        for state in sessions.values():
            if not state.billing_event_times:
                continue
            # Find most recent billing event in the correlation window.
            candidate_times = [t for t in state.billing_event_times if window_start <= t <= tx_time]
            if not candidate_times:
                continue
            latest_billing = max(candidate_times)
            distance_seconds = abs((tx_time - latest_billing).total_seconds())
            eligible.append((distance_seconds, state))

        if not eligible:
            continue

        eligible.sort(key=lambda item: item[0])
        closest_state = eligible[0][1]
        closest_state.has_purchase = True


def count_staff_sessions_excluded(
    *,
    db: Session,
    store_id: str,
    window: FunnelWindow | None = None,
) -> int:
    """Count staff visitor/session groups excluded from funnel."""
    conditions: list[Any] = [
        EventRecord.store_id == store_id,
        EventRecord.is_staff.is_(True),
    ]
    if window is not None:
        conditions = window.apply_event_conditions(conditions)

    rows = db.execute(
        select(EventRecord.session_id, EventRecord.visitor_id)
        .where(and_(*conditions))
        .distinct()
    ).all()

    session_keys = set()
    for session_id, visitor_id in rows:
        session_keys.add(str(session_id or visitor_id))
    return len(session_keys)


def count_reentries(events: list[EventRecord]) -> int:
    """Return count of REENTRY events among non-staff events."""
    return sum(1 for event in events if event.event_type == EventType.REENTRY.value)


def compute_stage_counts(sessions: dict[str, SessionFunnelState]) -> dict[str, int]:
    """Compute funnel stage counts from session states."""
    entry_count = 0
    zone_visit_count = 0
    billing_queue_count = 0
    purchase_count = 0

    for state in sessions.values():
        # If a session has downstream activity but no explicit ENTRY due to
        # camera occlusion/missed threshold, count it as entered for funnel
        # consistency. This prevents impossible funnels where zone > entry.
        effective_entry = state.has_entry or state.has_zone_visit or state.has_billing_queue or state.has_purchase
        if effective_entry:
            entry_count += 1
        if state.has_zone_visit:
            zone_visit_count += 1
        if state.has_billing_queue:
            billing_queue_count += 1
        if state.has_purchase:
            purchase_count += 1

    # Enforce monotonic funnel counts. This keeps outputs business-safe when
    # detection misses an earlier stage but later evidence exists.
    zone_visit_count = min(zone_visit_count, entry_count)
    billing_queue_count = min(billing_queue_count, zone_visit_count)
    purchase_count = min(purchase_count, billing_queue_count)

    return {
        "ENTRY": entry_count,
        "ZONE_VISIT": zone_visit_count,
        "BILLING_QUEUE": billing_queue_count,
        "PURCHASE": purchase_count,
    }


def drop_off_percent(previous_count: int, current_count: int) -> float:
    """Return percent drop-off from previous stage to current stage."""
    if previous_count <= 0:
        return 0.0
    dropped = max(previous_count - current_count, 0)
    return round((dropped / previous_count) * 100.0, 2)


def build_funnel_stages(stage_counts: dict[str, int]) -> list[FunnelStage]:
    """Build ordered FunnelStage response objects."""
    order = ["ENTRY", "ZONE_VISIT", "BILLING_QUEUE", "PURCHASE"]
    stages: list[FunnelStage] = []
    previous_count: int | None = None

    for stage_name in order:
        current_count = int(stage_counts.get(stage_name, 0))
        if previous_count is None:
            drop_count = 0
            drop_percent = 0.0
        else:
            drop_count = max(previous_count - current_count, 0)
            drop_percent = drop_off_percent(previous_count, current_count)

        stages.append(
            FunnelStage(
                stage=stage_name,  # type: ignore[arg-type]
                count=current_count,
                drop_off_from_previous=drop_count,
                drop_off_percent_from_previous=drop_percent,
            )
        )
        previous_count = current_count

    return stages


# -----------------------------------------------------------------------------
# Public service
# -----------------------------------------------------------------------------

def get_store_funnel(
    *,
    db: Session,
    store_id: str,
    start: datetime | None = None,
    end: datetime | None = None,
) -> StoreFunnelResponse:
    """Compute conversion funnel for a store."""
    window = normalize_window(start, end)

    try:
        events = load_customer_events(db=db, store_id=store_id, window=window)
        sessions = build_session_states(events)
        transactions = load_pos_transactions(db=db, store_id=store_id, window=window)
        correlate_purchases_to_sessions(sessions=sessions, transactions=transactions)

        stage_counts = compute_stage_counts(sessions)
        stages = build_funnel_stages(stage_counts)
        staff_sessions_excluded = count_staff_sessions_excluded(db=db, store_id=store_id, window=window)
        reentry_count = count_reentries(events)

        response = StoreFunnelResponse(
            store_id=store_id,
            stages=stages,
            session_count=len(sessions),
            reentry_count=reentry_count,
            staff_sessions_excluded=staff_sessions_excluded,
            generated_at=datetime_to_z(utc_now()) or "",
        )

        logger.info(
            "store_funnel_computed",
            extra={
                "store_id": store_id,
                "session_count": response.session_count,
                "reentry_count": response.reentry_count,
                "staff_sessions_excluded": response.staff_sessions_excluded,
                "entry_count": stage_counts.get("ENTRY", 0),
                "purchase_count": stage_counts.get("PURCHASE", 0),
            },
        )
        return response

    except OperationalError as exc:
        logger.exception("funnel_database_operational_error", extra={"store_id": store_id})
        raise DatabaseUnavailableError(original_error=exc) from exc
    except SQLAlchemyError as exc:
        logger.exception("funnel_database_error", extra={"store_id": store_id})
        raise DatabaseUnavailableError("Failed to compute store funnel.", original_error=exc) from exc


def get_funnel_debug_breakdown(
    *,
    db: Session,
    store_id: str,
    start: datetime | None = None,
    end: datetime | None = None,
) -> dict[str, Any]:
    """Return debug details for tests and smoke validation."""
    window = normalize_window(start, end)
    events = load_customer_events(db=db, store_id=store_id, window=window)
    sessions = build_session_states(events)
    transactions = load_pos_transactions(db=db, store_id=store_id, window=window)
    correlate_purchases_to_sessions(sessions=sessions, transactions=transactions)

    return {
        "store_id": store_id,
        "session_count": len(sessions),
        "pos_transaction_count": len(transactions),
        "reentry_count": count_reentries(events),
        "sessions": {
            session_id: {
                "visitor_id": state.visitor_id,
                "has_entry": state.has_entry,
                "has_reentry": state.has_reentry,
                "has_zone_visit": state.has_zone_visit,
                "has_billing_queue": state.has_billing_queue,
                "has_purchase": state.has_purchase,
                "billing_event_ids": state.billing_event_ids,
                "event_ids": state.event_ids,
                "first_seen": datetime_to_z(state.first_seen),
                "last_seen": datetime_to_z(state.last_seen),
            }
            for session_id, state in sessions.items()
        },
        "stage_counts": compute_stage_counts(sessions),
        "pos_correlation_window_minutes": settings.pos_correlation_window_minutes,
    }
