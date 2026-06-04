"""
AI PROMPT USED:
Generate enterprise-grade pytest tests for the Store Intelligence metrics API.
Cover unique visitor counting, staff exclusion, re-entry deduplication, POS
conversion correlation within 5 minutes, zero visitors, zero purchases, dwell by
zone, queue depth, abandonment rate, last event timestamp, direct service helper
behavior, and debug breakdown. Tests must align with hackathon requirements and
use shared fixtures from tests/conftest.py.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from app.metrics import calculate_conversion_rate, get_metrics_debug_breakdown, get_store_metrics
from app.models import EventRecord, EventType


# -----------------------------------------------------------------------------
# Basic metrics endpoint behavior
# -----------------------------------------------------------------------------

def test_metrics_empty_store_returns_zero_safe_response(client):
    response = client.get("/stores/STORE_BLR_999/metrics")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["store_id"] == "STORE_BLR_999"
    assert body["unique_visitors"] == 0
    assert body["converted_visitors"] == 0
    assert body["conversion_rate"] == 0.0
    assert body["avg_dwell_by_zone"] == {}
    assert body["queue_depth"] == 0
    assert body["abandonment_rate"] == 0.0
    assert body["total_events"] == 0
    assert body["staff_events_excluded"] == 0
    assert body["last_event_timestamp"] is None
    assert body["generated_at"]


def test_metrics_for_seeded_store_returns_expected_shape(client, seeded_store):
    response = client.get(f"/stores/{seeded_store}/metrics")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["store_id"] == seeded_store
    assert set(body.keys()) >= {
        "unique_visitors",
        "converted_visitors",
        "conversion_rate",
        "avg_dwell_by_zone",
        "queue_depth",
        "abandonment_rate",
        "total_events",
        "staff_events_excluded",
        "last_event_timestamp",
        "generated_at",
    }
    assert isinstance(body["avg_dwell_by_zone"], dict)
    assert body["total_events"] > 0


# -----------------------------------------------------------------------------
# Unique visitors, staff exclusion, re-entry deduplication
# -----------------------------------------------------------------------------

def test_unique_visitors_excludes_staff_and_deduplicates_reentry(client, make_journey, base_time):
    events = []
    events.extend(make_journey(visitor_id="VIS_CUSTOMER_001", start=base_time, converted=False, reentry=True))
    events.extend(make_journey(visitor_id="VIS_CUSTOMER_002", start=base_time + timedelta(minutes=1), converted=False))
    events.extend(make_journey(visitor_id="VIS_STAFF_001", start=base_time + timedelta(minutes=2), is_staff=True))

    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    response = client.get("/stores/STORE_BLR_002/metrics")
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["unique_visitors"] == 2
    assert body["staff_events_excluded"] > 0
    assert body["converted_visitors"] == 0
    assert body["conversion_rate"] == 0.0


def test_reentry_event_does_not_inflate_unique_visitors(client, make_event, base_time):
    events = [
        make_event(event_type=EventType.ENTRY.value, visitor_id="VIS_REENTRY_001", timestamp=base_time),
        make_event(event_type=EventType.EXIT.value, visitor_id="VIS_REENTRY_001", timestamp=base_time + timedelta(minutes=2)),
        make_event(event_type=EventType.REENTRY.value, visitor_id="VIS_REENTRY_001", timestamp=base_time + timedelta(minutes=5)),
        make_event(event_type=EventType.EXIT.value, visitor_id="VIS_REENTRY_001", timestamp=base_time + timedelta(minutes=7)),
    ]
    response = client.post("/events/ingest", json={"events": events})
    assert response.status_code == 200, response.text

    metrics = client.get("/stores/STORE_BLR_002/metrics").json()
    assert metrics["unique_visitors"] == 1


# -----------------------------------------------------------------------------
# POS conversion correlation
# -----------------------------------------------------------------------------

def test_metrics_counts_converted_visitor_with_pos_within_5_min_window(client, make_journey, add_pos, base_time):
    events = make_journey(visitor_id="VIS_CONVERTED_001", start=base_time, converted=True, queue_depth=2)
    response = client.post("/events/ingest", json={"events": events})
    assert response.status_code == 200, response.text

    add_pos(
        store_id="STORE_BLR_002",
        transaction_id="TXN_WITHIN_WINDOW",
        timestamp=base_time + timedelta(minutes=2, seconds=30),
        basket_value_inr=1299.0,
    )

    metrics = client.get("/stores/STORE_BLR_002/metrics").json()
    assert metrics["unique_visitors"] == 1
    assert metrics["converted_visitors"] == 1
    assert metrics["conversion_rate"] == 1.0


def test_metrics_does_not_count_pos_outside_correlation_window(client, make_journey, add_pos, base_time):
    events = make_journey(visitor_id="VIS_NOT_CONVERTED_001", start=base_time, converted=True, queue_depth=2)
    response = client.post("/events/ingest", json={"events": events})
    assert response.status_code == 200, response.text

    add_pos(
        store_id="STORE_BLR_002",
        transaction_id="TXN_OUTSIDE_WINDOW",
        timestamp=base_time + timedelta(minutes=20),
        basket_value_inr=1299.0,
    )

    metrics = client.get("/stores/STORE_BLR_002/metrics").json()
    assert metrics["unique_visitors"] == 1
    assert metrics["converted_visitors"] == 0
    assert metrics["conversion_rate"] == 0.0


def test_metrics_pos_in_different_store_does_not_convert_visitor(client, make_journey, add_pos, base_time):
    events = make_journey(visitor_id="VIS_STORE_ISOLATION", start=base_time, converted=True)
    response = client.post("/events/ingest", json={"events": events})
    assert response.status_code == 200, response.text

    add_pos(
        store_id="STORE_BLR_001",
        transaction_id="TXN_OTHER_STORE",
        timestamp=base_time + timedelta(minutes=2, seconds=30),
        basket_value_inr=999.0,
    )

    metrics = client.get("/stores/STORE_BLR_002/metrics").json()
    assert metrics["converted_visitors"] == 0
    assert metrics["conversion_rate"] == 0.0


def test_metrics_multiple_pos_transactions_do_not_overcount_same_visitor(client, make_journey, add_pos, base_time):
    events = make_journey(visitor_id="VIS_MULTI_POS", start=base_time, converted=True)
    response = client.post("/events/ingest", json={"events": events})
    assert response.status_code == 200, response.text

    add_pos(store_id="STORE_BLR_002", transaction_id="TXN_MULTI_001", timestamp=base_time + timedelta(minutes=2, seconds=20))
    add_pos(store_id="STORE_BLR_002", transaction_id="TXN_MULTI_002", timestamp=base_time + timedelta(minutes=2, seconds=50))

    metrics = client.get("/stores/STORE_BLR_002/metrics").json()
    assert metrics["unique_visitors"] == 1
    assert metrics["converted_visitors"] == 1
    assert metrics["conversion_rate"] == 1.0


# -----------------------------------------------------------------------------
# Dwell, queue, abandonment
# -----------------------------------------------------------------------------

def test_metrics_avg_dwell_by_zone(client, make_event, base_time):
    events = [
        make_event(event_type=EventType.ENTRY.value, visitor_id="VIS_DWELL_001", timestamp=base_time),
        make_event(event_type=EventType.ZONE_DWELL.value, visitor_id="VIS_DWELL_001", zone_id="SKINCARE", dwell_ms=30_000, timestamp=base_time + timedelta(seconds=40)),
        make_event(event_type=EventType.ZONE_DWELL.value, visitor_id="VIS_DWELL_002", zone_id="SKINCARE", dwell_ms=50_000, timestamp=base_time + timedelta(seconds=50)),
        make_event(event_type=EventType.ZONE_DWELL.value, visitor_id="VIS_DWELL_003", zone_id="GROCERY", dwell_ms=40_000, timestamp=base_time + timedelta(seconds=60)),
    ]
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    body = client.get("/stores/STORE_BLR_002/metrics").json()
    assert body["avg_dwell_by_zone"]["SKINCARE"] == pytest.approx(40_000.0)
    assert body["avg_dwell_by_zone"]["GROCERY"] == pytest.approx(40_000.0)


def test_metrics_staff_dwell_is_excluded_from_avg_dwell(client, make_event, base_time):
    events = [
        make_event(event_type=EventType.ZONE_DWELL.value, visitor_id="VIS_CUSTOMER_DWELL", zone_id="SKINCARE", dwell_ms=30_000, timestamp=base_time),
        make_event(event_type=EventType.ZONE_DWELL.value, visitor_id="VIS_STAFF_DWELL", zone_id="SKINCARE", dwell_ms=90_000, timestamp=base_time + timedelta(seconds=10), is_staff=True),
    ]
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    body = client.get("/stores/STORE_BLR_002/metrics").json()
    assert body["avg_dwell_by_zone"]["SKINCARE"] == pytest.approx(30_000.0)
    assert body["staff_events_excluded"] == 1


def test_metrics_queue_depth_uses_latest_queue_depth(client, make_event, base_time):
    events = [
        make_event(event_type=EventType.BILLING_QUEUE_JOIN.value, visitor_id="VIS_Q_001", zone_id="BILLING", timestamp=base_time, metadata={"queue_depth": 2}),
        make_event(event_type=EventType.BILLING_QUEUE_JOIN.value, visitor_id="VIS_Q_002", zone_id="BILLING", timestamp=base_time + timedelta(seconds=30), metadata={"queue_depth": 6}),
        make_event(event_type=EventType.BILLING_QUEUE_JOIN.value, visitor_id="VIS_Q_003", zone_id="BILLING", timestamp=base_time + timedelta(seconds=60), metadata={"queue_depth": 4}),
    ]
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    body = client.get("/stores/STORE_BLR_002/metrics").json()
    assert body["queue_depth"] == 4


def test_metrics_abandonment_rate_is_abandons_divided_by_joins(client, make_event, base_time):
    events = [
        make_event(event_type=EventType.BILLING_QUEUE_JOIN.value, visitor_id="VIS_AB_001", zone_id="BILLING", timestamp=base_time, metadata={"queue_depth": 2}),
        make_event(event_type=EventType.BILLING_QUEUE_JOIN.value, visitor_id="VIS_AB_002", zone_id="BILLING", timestamp=base_time + timedelta(seconds=10), metadata={"queue_depth": 2}),
        make_event(event_type=EventType.BILLING_QUEUE_ABANDON.value, visitor_id="VIS_AB_002", zone_id="BILLING", timestamp=base_time + timedelta(seconds=20), metadata={"queue_depth": 1}),
    ]
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    body = client.get("/stores/STORE_BLR_002/metrics").json()
    assert body["abandonment_rate"] == pytest.approx(0.5)


def test_metrics_abandon_without_join_is_safe_and_returns_one(client, make_event, base_time):
    event = make_event(
        event_type=EventType.BILLING_QUEUE_ABANDON.value,
        visitor_id="VIS_AB_NO_JOIN",
        zone_id="BILLING",
        timestamp=base_time,
        metadata={"queue_depth": 0},
    )
    ingest = client.post("/events/ingest", json={"events": [event]})
    assert ingest.status_code == 200, ingest.text

    body = client.get("/stores/STORE_BLR_002/metrics").json()
    assert body["abandonment_rate"] == pytest.approx(1.0)


# -----------------------------------------------------------------------------
# Time windows and last event timestamp
# -----------------------------------------------------------------------------

def test_metrics_optional_time_window_filters_events(client, make_event, base_time):
    events = [
        make_event(visitor_id="VIS_WINDOW_OLD", timestamp=base_time),
        make_event(visitor_id="VIS_WINDOW_NEW", timestamp=base_time + timedelta(hours=2)),
    ]
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    start = (base_time + timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    end = (base_time + timedelta(hours=3)).isoformat().replace("+00:00", "Z")
    response = client.get(f"/stores/STORE_BLR_002/metrics?start={start}&end={end}")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["unique_visitors"] == 1
    assert body["last_event_timestamp"] == (base_time + timedelta(hours=2)).isoformat(timespec="seconds").replace("+00:00", "Z")


def test_metrics_last_event_timestamp_is_latest_store_event(client, make_event, base_time):
    older = make_event(visitor_id="VIS_TS_001", timestamp=base_time)
    newer = make_event(visitor_id="VIS_TS_002", timestamp=base_time + timedelta(minutes=9))
    ingest = client.post("/events/ingest", json={"events": [older, newer]})
    assert ingest.status_code == 200, ingest.text

    body = client.get("/stores/STORE_BLR_002/metrics").json()
    assert body["last_event_timestamp"] == (base_time + timedelta(minutes=9)).isoformat(timespec="seconds").replace("+00:00", "Z")


# -----------------------------------------------------------------------------
# Direct service helpers and debug breakdown
# -----------------------------------------------------------------------------

def test_calculate_conversion_rate_zero_safe():
    assert calculate_conversion_rate(0, 0) == 0.0
    assert calculate_conversion_rate(0, 5) == 0.0
    assert calculate_conversion_rate(4, 1) == 0.25


def test_get_store_metrics_service_matches_endpoint(db_session, client, make_journey, add_pos, base_time):
    events = make_journey(visitor_id="VIS_SERVICE_001", start=base_time, converted=True)
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text
    add_pos(store_id="STORE_BLR_002", transaction_id="TXN_SERVICE_001", timestamp=base_time + timedelta(minutes=2, seconds=45))

    service_response = get_store_metrics(db=db_session, store_id="STORE_BLR_002")
    endpoint_response = client.get("/stores/STORE_BLR_002/metrics").json()

    assert service_response.unique_visitors == endpoint_response["unique_visitors"]
    assert service_response.converted_visitors == endpoint_response["converted_visitors"]
    assert service_response.conversion_rate == endpoint_response["conversion_rate"]


def test_metrics_debug_breakdown_exposes_correlation_inputs(db_session, client, make_journey, add_pos, base_time):
    events = make_journey(visitor_id="VIS_DEBUG_001", start=base_time, converted=True)
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text
    add_pos(store_id="STORE_BLR_002", transaction_id="TXN_DEBUG_001", timestamp=base_time + timedelta(minutes=2, seconds=30))

    debug = get_metrics_debug_breakdown(db=db_session, store_id="STORE_BLR_002")

    assert debug["store_id"] == "STORE_BLR_002"
    assert debug["billing_presence_event_count"] >= 1
    assert debug["pos_transaction_count"] == 1
    assert "VIS_DEBUG_001" in debug["billing_visitor_ids"]
    assert debug["pos_correlation_window_minutes"] >= 1


def test_debug_metrics_endpoint_returns_breakdown(client, seeded_store):
    response = client.get(f"/debug/stores/{seeded_store}/metrics")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["store_id"] == seeded_store
    assert "event_type_counts" in body
    assert "billing_presence_event_count" in body
    assert "pos_correlation_window_minutes" in body
