"""
AI PROMPT USED:
Generate enterprise-grade pytest tests for the Store Intelligence API ingestion
endpoint. Cover valid batch ingestion, duplicate event_id idempotency, partial
success with invalid records, direct JSON array support, batch size limit, empty
payload validation, semantic validation for ZONE_DWELL and BILLING_QUEUE_JOIN,
structured error response behavior, ingestion audit summary, and health snapshot
updates. Tests must align with the hackathon requirements and use shared fixtures
from tests/conftest.py.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import select

from app.config import settings
from app.models import EventRecord, EventType, IngestionBatch, IngestionStatus, StoreHealthSnapshot


# -----------------------------------------------------------------------------
# Acceptance-gate ingestion behavior
# -----------------------------------------------------------------------------

def test_ingest_single_valid_event_returns_success(client, valid_ingest_payload, db_session):
    response = client.post("/events/ingest", json=valid_ingest_payload)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["accepted_count"] == 1
    assert body["rejected_count"] == 0
    assert body["duplicate_count"] == 0
    assert body["batch_id"]
    assert "trace_id" in body
    assert body["failures"] == []

    stored_events = db_session.execute(select(EventRecord)).scalars().all()
    assert len(stored_events) == 1
    assert stored_events[0].event_id == valid_ingest_payload["events"][0]["event_id"]
    assert stored_events[0].store_id == "STORE_BLR_002"
    assert stored_events[0].event_type == EventType.ENTRY.value


def test_ingest_direct_json_array_is_supported(client, make_event, db_session):
    events = [
        make_event(event_type=EventType.ENTRY.value, visitor_id="VIS_ARRAY_001"),
        make_event(event_type=EventType.ZONE_ENTER.value, visitor_id="VIS_ARRAY_001", zone_id="SKINCARE"),
    ]

    response = client.post("/events/ingest", json=events)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["accepted_count"] == 2
    assert body["rejected_count"] == 0

    count = db_session.query(EventRecord).count()
    assert count == 2


def test_ingest_multi_event_payload_persists_all_valid_events(client, multi_event_payload, db_session):
    response = client.post("/events/ingest", json=multi_event_payload)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["accepted_count"] == len(multi_event_payload["events"])
    assert body["rejected_count"] == 0

    stored_count = db_session.query(EventRecord).count()
    assert stored_count == len(multi_event_payload["events"])

    staff_count = db_session.query(EventRecord).filter(EventRecord.is_staff.is_(True)).count()
    assert staff_count > 0


# -----------------------------------------------------------------------------
# Idempotency and duplicate handling
# -----------------------------------------------------------------------------

def test_ingest_duplicate_event_id_is_idempotent(client, valid_ingest_payload, db_session):
    first = client.post("/events/ingest", json=valid_ingest_payload)
    second = client.post("/events/ingest", json=valid_ingest_payload)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text

    first_body = first.json()
    second_body = second.json()

    assert first_body["accepted_count"] == 1
    assert first_body["duplicate_count"] == 0
    assert second_body["accepted_count"] == 0
    assert second_body["duplicate_count"] == 1
    assert second_body["rejected_count"] == 0
    assert second_body["success"] is True

    assert db_session.query(EventRecord).count() == 1
    assert db_session.query(IngestionBatch).count() == 2


def test_ingest_mixed_new_and_duplicate_events(client, make_event, db_session):
    duplicate_event = make_event(event_id="EVT_DUPLICATE_FIXED", visitor_id="VIS_DUP_001")
    first = client.post("/events/ingest", json={"events": [duplicate_event]})
    assert first.status_code == 200, first.text

    new_event = make_event(visitor_id="VIS_DUP_002")
    second = client.post("/events/ingest", json={"events": [duplicate_event, new_event]})

    assert second.status_code == 200, second.text
    body = second.json()
    assert body["success"] is True
    assert body["accepted_count"] == 1
    assert body["duplicate_count"] == 1
    assert body["rejected_count"] == 0
    assert db_session.query(EventRecord).count() == 2


# -----------------------------------------------------------------------------
# Partial success and validation failures
# -----------------------------------------------------------------------------

def test_ingest_partial_success_stores_valid_and_reports_invalid(client, make_event, db_session):
    valid = make_event(visitor_id="VIS_PARTIAL_VALID")
    invalid = make_event(visitor_id="VIS_PARTIAL_INVALID")
    invalid.pop("store_id")

    response = client.post("/events/ingest", json={"events": [valid, invalid]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is False
    assert body["accepted_count"] == 1
    assert body["rejected_count"] >= 1
    assert body["duplicate_count"] == 0
    assert body["failures"]
    assert body["failures"][0]["index"] == 1
    assert body["failures"][0]["error_code"] == "INVALID_EVENT_SCHEMA"

    stored_events = db_session.execute(select(EventRecord)).scalars().all()
    assert len(stored_events) == 1
    assert stored_events[0].visitor_id == "VIS_PARTIAL_VALID"


def test_ingest_rejects_non_object_event_but_accepts_valid_neighbor(client, make_event, db_session):
    valid = make_event(visitor_id="VIS_VALID_NEIGHBOR")
    response = client.post("/events/ingest", json={"events": ["not-an-event", valid]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is False
    assert body["accepted_count"] == 1
    assert body["rejected_count"] == 1
    assert body["failures"][0]["index"] == 0
    assert db_session.query(EventRecord).count() == 1


def test_ingest_invalid_event_type_is_structured_failure(client, make_event, db_session):
    invalid = make_event(visitor_id="VIS_BAD_TYPE")
    invalid["event_type"] = "NOT_A_REAL_EVENT"

    response = client.post("/events/ingest", json={"events": [invalid]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is False
    assert body["accepted_count"] == 0
    assert body["rejected_count"] >= 1
    assert body["failures"][0]["index"] == 0
    assert body["failures"][0]["error_code"] == "INVALID_EVENT_SCHEMA"
    assert db_session.query(EventRecord).count() == 0


def test_ingest_zone_dwell_requires_minimum_dwell(client, make_event, db_session):
    invalid = make_event(
        event_type=EventType.ZONE_DWELL.value,
        visitor_id="VIS_SHORT_DWELL",
        zone_id="SKINCARE",
        dwell_ms=5_000,
    )

    response = client.post("/events/ingest", json={"events": [invalid]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is False
    assert body["accepted_count"] == 0
    assert body["rejected_count"] >= 1
    assert "ZONE_DWELL" in body["failures"][0]["message"] or "dwell_ms" in body["failures"][0]["message"]
    assert db_session.query(EventRecord).count() == 0


def test_ingest_billing_queue_join_requires_positive_queue_depth(client, make_event, db_session):
    invalid = make_event(
        event_type=EventType.BILLING_QUEUE_JOIN.value,
        visitor_id="VIS_BAD_QUEUE",
        zone_id="BILLING",
        metadata={"queue_depth": 0},
    )

    response = client.post("/events/ingest", json={"events": [invalid]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is False
    assert body["accepted_count"] == 0
    assert body["rejected_count"] >= 1
    assert "queue_depth" in body["failures"][0]["message"]
    assert db_session.query(EventRecord).count() == 0


# -----------------------------------------------------------------------------
# Batch-level validation and structured errors
# -----------------------------------------------------------------------------

def test_ingest_empty_events_array_returns_structured_error(client):
    response = client.post("/events/ingest", json={"events": []})

    assert response.status_code == 422, response.text
    body = response.json()
    assert body["success"] is False
    assert body["error_code"] in {"INVALID_EVENT_SCHEMA", "VALIDATION_ERROR"}
    assert body["message"]
    assert "trace_id" in body


def test_ingest_missing_events_key_returns_structured_error(client):
    response = client.post("/events/ingest", json={"items": []})

    assert response.status_code == 422, response.text
    body = response.json()
    assert body["success"] is False
    assert body["error_code"] == "INVALID_EVENT_SCHEMA"
    assert "events" in body["message"]
    assert "trace_id" in body


def test_ingest_batch_larger_than_500_returns_413(client, make_event):
    events = [make_event(event_id=f"EVT_BIG_BATCH_{idx}", visitor_id=f"VIS_BIG_{idx}") for idx in range(settings.max_ingest_batch_size + 1)]

    response = client.post("/events/ingest", json={"events": events})

    assert response.status_code == 413, response.text
    body = response.json()
    assert body["success"] is False
    assert body["error_code"] == "INGEST_BATCH_TOO_LARGE"
    assert str(settings.max_ingest_batch_size) in body["message"]


def test_ingest_malformed_body_type_returns_structured_error(client):
    response = client.post("/events/ingest", json="not-a-json-object-or-array")

    assert response.status_code == 422, response.text
    body = response.json()
    assert body["success"] is False
    assert body["error_code"] == "INVALID_EVENT_SCHEMA"
    assert "array" in body["message"].lower()


# -----------------------------------------------------------------------------
# Audit and health snapshot side effects
# -----------------------------------------------------------------------------

def test_ingestion_batch_audit_row_is_created(client, multi_event_payload, db_session):
    response = client.post("/events/ingest", json=multi_event_payload)
    assert response.status_code == 200, response.text
    body = response.json()

    batch = db_session.execute(select(IngestionBatch).where(IngestionBatch.batch_id == body["batch_id"])).scalar_one_or_none()
    assert batch is not None
    assert batch.status == IngestionStatus.SUCCESS.value
    assert batch.requested_count == len(multi_event_payload["events"])
    assert batch.accepted_count == len(multi_event_payload["events"])
    assert batch.rejected_count == 0
    assert "STORE_BLR_002" in batch.store_ids()


def test_partial_ingestion_batch_audit_records_failures(client, make_event, db_session):
    valid = make_event(visitor_id="VIS_AUDIT_VALID")
    invalid = make_event(visitor_id="VIS_AUDIT_INVALID")
    invalid["confidence"] = 99

    response = client.post("/events/ingest", json={"events": [valid, invalid]})
    assert response.status_code == 200, response.text
    body = response.json()

    batch = db_session.execute(select(IngestionBatch).where(IngestionBatch.batch_id == body["batch_id"])).scalar_one()
    assert batch.status == IngestionStatus.PARTIAL_SUCCESS.value
    assert batch.accepted_count == 1
    assert batch.rejected_count >= 1
    assert batch.errors()


def test_store_health_snapshot_updates_after_ingestion(client, make_event, base_time, db_session):
    older = make_event(visitor_id="VIS_HEALTH_001", timestamp=base_time)
    newer = make_event(visitor_id="VIS_HEALTH_001", event_type=EventType.EXIT.value, timestamp=base_time + timedelta(minutes=5))

    response = client.post("/events/ingest", json={"events": [older, newer]})
    assert response.status_code == 200, response.text

    snapshot = db_session.execute(
        select(StoreHealthSnapshot).where(StoreHealthSnapshot.store_id == "STORE_BLR_002")
    ).scalar_one_or_none()

    assert snapshot is not None
    assert snapshot.last_event_id == newer["event_id"]
    assert snapshot.total_events_seen == 2
    assert snapshot.status == "OK"


# -----------------------------------------------------------------------------
# Request logging / response tracing contract
# -----------------------------------------------------------------------------

def test_ingest_response_includes_trace_header(client, valid_ingest_payload):
    response = client.post("/events/ingest", json=valid_ingest_payload, headers={"X-Trace-Id": "TRACE_TEST_123"})

    assert response.status_code == 200, response.text
    assert response.headers.get("X-Trace-Id") == "TRACE_TEST_123"
    assert response.json()["trace_id"] == "TRACE_TEST_123"


def test_ingest_accepts_low_confidence_event_when_configured(client, make_event, db_session):
    low_conf = make_event(visitor_id="VIS_LOW_CONF", confidence=0.12)

    response = client.post("/events/ingest", json={"events": [low_conf]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["accepted_count"] == 1
    stored = db_session.execute(select(EventRecord).where(EventRecord.visitor_id == "VIS_LOW_CONF")).scalar_one()
    assert stored.confidence == pytest.approx(0.12)


# -----------------------------------------------------------------------------
# JSONL helper compatibility through API shape
# -----------------------------------------------------------------------------

def test_ingest_payload_created_from_jsonl_fixture(client, sample_jsonl_file, db_session):
    events = []
    for line in sample_jsonl_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(__import__("json").loads(line))

    response = client.post("/events/ingest", json={"events": events})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["accepted_count"] == 3
    assert db_session.query(EventRecord).count() == 3
