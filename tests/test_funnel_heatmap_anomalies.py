"""
AI PROMPT USED:
Generate enterprise-grade pytest tests for the Store Intelligence funnel, heatmap,
and anomalies APIs. Cover entry-zone-billing-purchase funnel, staff exclusion,
re-entry behavior, zero purchase, monotonic funnel protection, heatmap zone visit
frequency, average dwell, normalized scores, low-confidence flag under 20 sessions,
queue spike anomalies, conversion drop anomalies, dead spot anomalies, empty-store
safety, direct service helpers, and hidden debug endpoints. Tests must align with
hackathon requirements and use shared fixtures from tests/conftest.py.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from app.anomalies import get_anomaly_debug_breakdown, get_store_anomalies
from app.funnel import get_funnel_debug_breakdown, get_store_funnel
from app.heatmap import get_heatmap_debug_breakdown, get_store_heatmap
from app.models import EventType
from app.schemas import AnomalyType


# -----------------------------------------------------------------------------
# Funnel endpoint acceptance tests
# -----------------------------------------------------------------------------

def test_funnel_empty_store_returns_zero_safe_response(client):
    response = client.get("/stores/STORE_EMPTY/funnel")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["store_id"] == "STORE_EMPTY"
    assert body["session_count"] == 0
    assert body["reentry_count"] == 0
    assert body["staff_sessions_excluded"] == 0
    assert [stage["stage"] for stage in body["stages"]] == ["ENTRY", "ZONE_VISIT", "BILLING_QUEUE", "PURCHASE"]
    assert all(stage["count"] == 0 for stage in body["stages"])
    assert all(stage["drop_off_from_previous"] == 0 for stage in body["stages"])
    assert body["generated_at"]


def test_funnel_counts_entry_zone_billing_purchase(client, make_journey, add_pos, base_time):
    events = make_journey(visitor_id="VIS_FUNNEL_001", start=base_time, converted=True)
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    add_pos(store_id="STORE_BLR_002", transaction_id="TXN_FUNNEL_001", timestamp=base_time + timedelta(minutes=2, seconds=30))

    response = client.get("/stores/STORE_BLR_002/funnel")
    assert response.status_code == 200, response.text
    body = response.json()
    stage_counts = {stage["stage"]: stage["count"] for stage in body["stages"]}

    assert stage_counts["ENTRY"] == 1
    assert stage_counts["ZONE_VISIT"] == 1
    assert stage_counts["BILLING_QUEUE"] == 1
    assert stage_counts["PURCHASE"] == 1
    assert body["session_count"] == 1


def test_funnel_zero_purchase_has_dropoff_at_purchase(client, make_journey, base_time):
    events = make_journey(visitor_id="VIS_NO_PURCHASE", start=base_time, converted=True)
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    response = client.get("/stores/STORE_BLR_002/funnel")
    assert response.status_code == 200, response.text
    body = response.json()
    stages = {stage["stage"]: stage for stage in body["stages"]}

    assert stages["ENTRY"]["count"] == 1
    assert stages["BILLING_QUEUE"]["count"] == 1
    assert stages["PURCHASE"]["count"] == 0
    assert stages["PURCHASE"]["drop_off_from_previous"] == 1
    assert stages["PURCHASE"]["drop_off_percent_from_previous"] == pytest.approx(100.0)


def test_funnel_excludes_staff_sessions(client, make_journey, base_time):
    events = []
    events.extend(make_journey(visitor_id="VIS_CUSTOMER_FUNNEL", start=base_time, converted=False))
    events.extend(make_journey(visitor_id="VIS_STAFF_FUNNEL", start=base_time + timedelta(minutes=1), is_staff=True))

    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    body = client.get("/stores/STORE_BLR_002/funnel").json()
    stages = {stage["stage"]: stage["count"] for stage in body["stages"]}
    assert stages["ENTRY"] == 1
    assert body["staff_sessions_excluded"] == 1


def test_funnel_reentry_count_does_not_create_new_session_when_session_id_same(client, make_journey, base_time):
    events = make_journey(visitor_id="VIS_REENTRY_FUNNEL", start=base_time, converted=False, reentry=True)
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    body = client.get("/stores/STORE_BLR_002/funnel").json()
    assert body["session_count"] == 1
    assert body["reentry_count"] == 1
    assert {stage["stage"]: stage["count"] for stage in body["stages"]}["ENTRY"] == 1


def test_funnel_monotonic_protection_when_entry_missing(client, make_event, add_pos, base_time):
    events = [
        make_event(event_type=EventType.ZONE_ENTER.value, visitor_id="VIS_MISSING_ENTRY", zone_id="SKINCARE", timestamp=base_time),
        make_event(event_type=EventType.BILLING_QUEUE_JOIN.value, visitor_id="VIS_MISSING_ENTRY", zone_id="BILLING", timestamp=base_time + timedelta(minutes=1), metadata={"queue_depth": 1}),
    ]
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text
    add_pos(store_id="STORE_BLR_002", transaction_id="TXN_MISSING_ENTRY", timestamp=base_time + timedelta(minutes=1, seconds=30))

    body = client.get("/stores/STORE_BLR_002/funnel").json()
    stage_counts = {stage["stage"]: stage["count"] for stage in body["stages"]}

    assert stage_counts["ENTRY"] == 1
    assert stage_counts["ZONE_VISIT"] <= stage_counts["ENTRY"]
    assert stage_counts["BILLING_QUEUE"] <= stage_counts["ZONE_VISIT"]
    assert stage_counts["PURCHASE"] <= stage_counts["BILLING_QUEUE"]


# -----------------------------------------------------------------------------
# Heatmap endpoint acceptance tests
# -----------------------------------------------------------------------------

def test_heatmap_empty_store_returns_low_confidence_empty_zones(client):
    response = client.get("/stores/STORE_EMPTY/heatmap")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["store_id"] == "STORE_EMPTY"
    assert body["zones"] == []
    assert body["session_count"] == 0
    assert body["low_confidence"] is True
    assert body["generated_at"]


def test_heatmap_returns_zone_frequency_dwell_and_scores(client, make_event, base_time):
    events = [
        make_event(event_type=EventType.ENTRY.value, visitor_id="VIS_HM_001", timestamp=base_time),
        make_event(event_type=EventType.ZONE_ENTER.value, visitor_id="VIS_HM_001", zone_id="SKINCARE", timestamp=base_time + timedelta(seconds=10)),
        make_event(event_type=EventType.ZONE_DWELL.value, visitor_id="VIS_HM_001", zone_id="SKINCARE", dwell_ms=40_000, timestamp=base_time + timedelta(seconds=50)),
        make_event(event_type=EventType.ZONE_ENTER.value, visitor_id="VIS_HM_002", zone_id="GROCERY", timestamp=base_time + timedelta(seconds=20)),
        make_event(event_type=EventType.ZONE_DWELL.value, visitor_id="VIS_HM_002", zone_id="GROCERY", dwell_ms=30_000, timestamp=base_time + timedelta(seconds=60)),
        make_event(event_type=EventType.ZONE_ENTER.value, visitor_id="VIS_HM_003", zone_id="SKINCARE", timestamp=base_time + timedelta(seconds=30)),
    ]
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    response = client.get("/stores/STORE_BLR_002/heatmap")
    assert response.status_code == 200, response.text
    body = response.json()
    zones = {zone["zone_id"]: zone for zone in body["zones"]}

    assert "SKINCARE" in zones
    assert "GROCERY" in zones
    assert zones["SKINCARE"]["visit_count"] == 3
    assert zones["GROCERY"]["visit_count"] == 2
    assert zones["SKINCARE"]["avg_dwell_ms"] == pytest.approx(40_000.0)
    assert zones["GROCERY"]["avg_dwell_ms"] == pytest.approx(30_000.0)
    assert 0.0 <= zones["SKINCARE"]["normalized_score"] <= 100.0
    assert body["low_confidence"] is True


def test_heatmap_staff_events_are_excluded(client, make_event, base_time):
    events = [
        make_event(event_type=EventType.ZONE_ENTER.value, visitor_id="VIS_HM_CUSTOMER", zone_id="SKINCARE", timestamp=base_time),
        make_event(event_type=EventType.ZONE_ENTER.value, visitor_id="VIS_HM_STAFF", zone_id="BILLING", timestamp=base_time + timedelta(seconds=1), is_staff=True),
    ]
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    body = client.get("/stores/STORE_BLR_002/heatmap").json()
    zone_ids = {zone["zone_id"] for zone in body["zones"]}
    assert "SKINCARE" in zone_ids
    assert "BILLING" not in zone_ids


def test_heatmap_confidence_high_when_20_sessions_exist(client, make_event, base_time):
    events = []
    for idx in range(20):
        visitor_id = f"VIS_HM_CONF_{idx:03d}"
        events.append(make_event(event_type=EventType.ENTRY.value, visitor_id=visitor_id, timestamp=base_time + timedelta(seconds=idx)))
        events.append(make_event(event_type=EventType.ZONE_ENTER.value, visitor_id=visitor_id, zone_id="SKINCARE", timestamp=base_time + timedelta(seconds=idx + 30)))

    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    body = client.get("/stores/STORE_BLR_002/heatmap").json()
    assert body["session_count"] == 20
    assert body["low_confidence"] is False
    assert all(zone["confidence"] == "HIGH" for zone in body["zones"])


# -----------------------------------------------------------------------------
# Anomaly endpoint acceptance tests
# -----------------------------------------------------------------------------

def test_anomalies_empty_store_returns_no_active_anomalies(client):
    response = client.get("/stores/STORE_EMPTY/anomalies")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["store_id"] == "STORE_EMPTY"
    assert body["anomalies"] == []
    assert body["active_count"] == 0
    assert body["generated_at"]


def test_anomalies_detects_billing_queue_spike(client, make_event, base_time):
    event = make_event(
        event_type=EventType.BILLING_QUEUE_JOIN.value,
        visitor_id="VIS_QUEUE_SPIKE",
        zone_id="BILLING",
        timestamp=base_time,
        metadata={"queue_depth": 9},
    )
    ingest = client.post("/events/ingest", json={"events": [event]})
    assert ingest.status_code == 200, ingest.text

    body = client.get("/stores/STORE_BLR_002/anomalies").json()
    anomalies = body["anomalies"]
    queue = [a for a in anomalies if a["type"] == AnomalyType.BILLING_QUEUE_SPIKE.value]
    assert queue
    assert queue[0]["severity"] == "CRITICAL"
    assert queue[0]["triggering_event_ids"] == [event["event_id"]]
    assert queue[0]["metric_value"] == pytest.approx(9.0)


def test_anomalies_detects_conversion_drop_when_no_pos(client, make_journey, base_time):
    events = []
    events.extend(make_journey(visitor_id="VIS_CONV_DROP_001", start=base_time, converted=True))
    events.extend(make_journey(visitor_id="VIS_CONV_DROP_002", start=base_time + timedelta(minutes=1), converted=False))

    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    body = client.get("/stores/STORE_BLR_002/anomalies").json()
    conversion = [a for a in body["anomalies"] if a["type"] == AnomalyType.CONVERSION_DROP.value]
    assert conversion
    assert conversion[0]["severity"] in {"WARN", "CRITICAL"}
    assert conversion[0]["triggering_event_ids"]
    assert conversion[0]["metric_value"] == pytest.approx(0.0)


def test_anomalies_no_conversion_drop_when_rate_above_warn_threshold(client, make_journey, add_pos, base_time):
    events = make_journey(visitor_id="VIS_GOOD_CONVERSION", start=base_time, converted=True)
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text
    add_pos(store_id="STORE_BLR_002", transaction_id="TXN_GOOD_CONVERSION", timestamp=base_time + timedelta(minutes=2, seconds=30))

    body = client.get("/stores/STORE_BLR_002/anomalies").json()
    assert all(a["type"] != AnomalyType.CONVERSION_DROP.value for a in body["anomalies"])


def test_anomalies_detects_zone_dead_spot(client, make_event, base_time):
    event = make_event(
        event_type=EventType.ZONE_DWELL.value,
        visitor_id="VIS_DEAD_SPOT",
        zone_id="LOW_TRAFFIC_ZONE",
        dwell_ms=30_000,
        timestamp=base_time,
    )
    ingest = client.post("/events/ingest", json={"events": [event]})
    assert ingest.status_code == 200, ingest.text

    body = client.get("/stores/STORE_BLR_002/anomalies").json()
    dead_spots = [a for a in body["anomalies"] if a["type"] == AnomalyType.ZONE_DEAD_SPOT.value]
    assert dead_spots
    assert "LOW_TRAFFIC_ZONE" in dead_spots[0]["message"]
    assert dead_spots[0]["triggering_event_ids"]


def test_anomalies_excludes_billing_zone_from_dead_spot(client, make_event, base_time):
    event = make_event(
        event_type=EventType.ZONE_DWELL.value,
        visitor_id="VIS_BILLING_LOW",
        zone_id="BILLING",
        dwell_ms=30_000,
        timestamp=base_time,
    )
    ingest = client.post("/events/ingest", json={"events": [event]})
    assert ingest.status_code == 200, ingest.text

    body = client.get("/stores/STORE_BLR_002/anomalies").json()
    assert all("BILLING" not in a["message"] for a in body["anomalies"] if a["type"] == AnomalyType.ZONE_DEAD_SPOT.value)


# -----------------------------------------------------------------------------
# Direct service helper and debug endpoint tests
# -----------------------------------------------------------------------------

def test_direct_funnel_service_matches_endpoint(db_session, client, make_journey, add_pos, base_time):
    events = make_journey(visitor_id="VIS_SERVICE_FUNNEL", start=base_time, converted=True)
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text
    add_pos(store_id="STORE_BLR_002", transaction_id="TXN_SERVICE_FUNNEL", timestamp=base_time + timedelta(minutes=2, seconds=30))

    service = get_store_funnel(db=db_session, store_id="STORE_BLR_002")
    endpoint = client.get("/stores/STORE_BLR_002/funnel").json()

    assert service.session_count == endpoint["session_count"]
    assert [stage.stage for stage in service.stages] == [stage["stage"] for stage in endpoint["stages"]]


def test_direct_heatmap_service_matches_endpoint(db_session, client, make_event, base_time):
    events = [
        make_event(event_type=EventType.ZONE_ENTER.value, visitor_id="VIS_SERVICE_HM", zone_id="SKINCARE", timestamp=base_time),
        make_event(event_type=EventType.ZONE_DWELL.value, visitor_id="VIS_SERVICE_HM", zone_id="SKINCARE", dwell_ms=35_000, timestamp=base_time + timedelta(seconds=40)),
    ]
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    service = get_store_heatmap(db=db_session, store_id="STORE_BLR_002")
    endpoint = client.get("/stores/STORE_BLR_002/heatmap").json()

    assert service.session_count == endpoint["session_count"]
    assert len(service.zones) == len(endpoint["zones"])


def test_direct_anomaly_service_matches_endpoint(db_session, client, make_event, base_time):
    event = make_event(
        event_type=EventType.BILLING_QUEUE_JOIN.value,
        visitor_id="VIS_SERVICE_ANOM",
        zone_id="BILLING",
        timestamp=base_time,
        metadata={"queue_depth": 10},
    )
    ingest = client.post("/events/ingest", json={"events": [event]})
    assert ingest.status_code == 200, ingest.text

    service = get_store_anomalies(db=db_session, store_id="STORE_BLR_002")
    endpoint = client.get("/stores/STORE_BLR_002/anomalies").json()

    assert service.active_count == endpoint["active_count"]
    assert any(a.type == AnomalyType.BILLING_QUEUE_SPIKE for a in service.anomalies)


def test_debug_endpoints_return_breakdowns(client, seeded_store):
    for endpoint in (
        f"/debug/stores/{seeded_store}/funnel",
        f"/debug/stores/{seeded_store}/heatmap",
        f"/debug/stores/{seeded_store}/anomalies",
    ):
        response = client.get(endpoint)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["store_id"] == seeded_store


def test_debug_breakdown_helpers(db_session, client, make_journey, base_time):
    events = make_journey(visitor_id="VIS_DEBUG_ALL", start=base_time, converted=True)
    ingest = client.post("/events/ingest", json={"events": events})
    assert ingest.status_code == 200, ingest.text

    funnel_debug = get_funnel_debug_breakdown(db=db_session, store_id="STORE_BLR_002")
    heatmap_debug = get_heatmap_debug_breakdown(db=db_session, store_id="STORE_BLR_002")
    anomaly_debug = get_anomaly_debug_breakdown(db=db_session, store_id="STORE_BLR_002")

    assert funnel_debug["store_id"] == "STORE_BLR_002"
    assert heatmap_debug["store_id"] == "STORE_BLR_002"
    assert anomaly_debug["store_id"] == "STORE_BLR_002"
    assert "stage_counts" in funnel_debug
    assert "zones" in heatmap_debug
    assert "conversion_rate" in anomaly_debug


# -----------------------------------------------------------------------------
# Time-window filtering across services
# -----------------------------------------------------------------------------

def test_funnel_heatmap_anomalies_time_window_filters_old_events(client, make_event, base_time):
    old_event = make_event(event_type=EventType.BILLING_QUEUE_JOIN.value, visitor_id="VIS_OLD", zone_id="BILLING", timestamp=base_time, metadata={"queue_depth": 10})
    new_event = make_event(event_type=EventType.ENTRY.value, visitor_id="VIS_NEW", timestamp=base_time + timedelta(hours=2))
    ingest = client.post("/events/ingest", json={"events": [old_event, new_event]})
    assert ingest.status_code == 200, ingest.text

    start = (base_time + timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    end = (base_time + timedelta(hours=3)).isoformat().replace("+00:00", "Z")

    funnel = client.get(f"/stores/STORE_BLR_002/funnel?start={start}&end={end}").json()
    heatmap = client.get(f"/stores/STORE_BLR_002/heatmap?start={start}&end={end}").json()
    anomalies = client.get(f"/stores/STORE_BLR_002/anomalies?start={start}&end={end}").json()

    assert {stage["stage"]: stage["count"] for stage in funnel["stages"]}["ENTRY"] == 1
    assert heatmap["zones"] == []
    assert all(a["type"] != AnomalyType.BILLING_QUEUE_SPIKE.value for a in anomalies["anomalies"])
