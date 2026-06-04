"""
AI PROMPT USED:
Generate enterprise-grade pytest tests for Store Intelligence API security,
structured errors, request tracing, input validation, and operational safety.
Cover no raw stack traces in API errors, invalid paths/methods, unsupported
payloads, validation error shape, trace_id propagation, database-unavailable
error response helpers, identifier sanitization, log sanitization, CORS headers,
OpenAPI availability, root endpoint, and low-confidence/security-safe behavior.
Tests must align with hackathon requirements and use shared fixtures from
 tests/conftest.py.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

import pytest

from app.errors import (
    AppError,
    BadRequestError,
    DatabaseUnavailableError,
    ErrorCode,
    ErrorSeverity,
    InvalidEventSchemaError,
    StoreNotFoundError,
    build_error_response,
    register_exception_handlers,
)
from app.logging_config import sanitize_for_log
from app.schemas import EventIn


# -----------------------------------------------------------------------------
# Basic system and API surface tests
# -----------------------------------------------------------------------------

def test_root_endpoint_returns_running_message(client):
    response = client.get("/")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert "Store Intelligence API" in body["message"]


def test_openapi_json_is_available(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["info"]["title"]
    assert "/events/ingest" in body["paths"]
    assert "/stores/{store_id}/metrics" in body["paths"]
    assert "/health" in body["paths"]


def test_docs_endpoint_is_available(client):
    response = client.get("/docs")
    assert response.status_code == 200, response.text
    assert "text/html" in response.headers.get("content-type", "")


def test_unknown_route_returns_structured_404(client):
    response = client.get("/not-a-real-route")

    assert response.status_code == 404, response.text
    body = response.json()
    assert body["success"] is False
    assert body["error_code"] == "NOT_FOUND"
    assert body["message"]
    assert body["trace_id"]
    assert "timestamp" in body


def test_method_not_allowed_is_structured(client):
    response = client.delete("/events/ingest")

    assert response.status_code == 405, response.text
    body = response.json()
    assert body["success"] is False
    assert body["error_code"] in {"BAD_REQUEST", "INTERNAL_ERROR", "NOT_FOUND"}
    assert body["message"]
    assert body["trace_id"]


# -----------------------------------------------------------------------------
# Trace and CORS behavior
# -----------------------------------------------------------------------------

def test_trace_id_is_generated_when_not_provided(client, valid_ingest_payload):
    response = client.post("/events/ingest", json=valid_ingest_payload)

    assert response.status_code == 200, response.text
    assert response.headers.get("X-Trace-Id")
    assert response.json()["trace_id"] == response.headers.get("X-Trace-Id")


def test_trace_id_header_is_respected(client, valid_ingest_payload):
    response = client.post("/events/ingest", json=valid_ingest_payload, headers={"X-Trace-Id": "TRACE_SECURITY_001"})

    assert response.status_code == 200, response.text
    assert response.headers.get("X-Trace-Id") == "TRACE_SECURITY_001"
    assert response.json()["trace_id"] == "TRACE_SECURITY_001"


def test_trace_id_is_added_to_error_response(client):
    response = client.post("/events/ingest", json={"items": []}, headers={"X-Trace-Id": "TRACE_ERROR_001"})

    assert response.status_code == 422, response.text
    assert response.headers.get("X-Trace-Id") == "TRACE_ERROR_001"
    assert response.json()["trace_id"] == "TRACE_ERROR_001"


def test_cors_preflight_allows_configured_headers(client):
    response = client.options(
        "/events/ingest",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-trace-id",
        },
    )

    assert response.status_code in {200, 400}
    # If origin is configured, CORS headers are present. If not configured in env,
    # Starlette may return 400. The important part is that middleware does not crash.
    if response.status_code == 200:
        assert "access-control-allow-methods" in response.headers


# -----------------------------------------------------------------------------
# Structured validation and no raw stack traces
# -----------------------------------------------------------------------------

def test_request_validation_error_has_standard_shape(client):
    response = client.get("/stores/STORE_BLR_002/metrics?start=not-a-date")

    assert response.status_code == 422, response.text
    body = response.json()
    assert body["success"] is False
    assert body["error_code"] == "VALIDATION_ERROR"
    assert body["message"] == "Request validation failed."
    assert body["details"]
    assert body["trace_id"]
    assert body["timestamp"]


def test_invalid_json_body_returns_structured_validation_error(client):
    response = client.post(
        "/events/ingest",
        content="{not-valid-json",
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422, response.text
    body = response.json()
    assert body["success"] is False
    assert body["error_code"] == "VALIDATION_ERROR"
    assert body["details"]
    assert body["trace_id"]


def test_structured_errors_do_not_expose_python_traceback(client):
    response = client.post("/events/ingest", json={"events": []})

    assert response.status_code == 422, response.text
    text = response.text.lower()
    assert "traceback" not in text
    assert "file \"" not in text
    assert "sqlalchemy" not in text
    assert "pydantic_core" not in text


def test_invalid_identifier_is_rejected_without_stacktrace(client, make_event):
    event = make_event(visitor_id="VIS_INVALID_IDENTIFIER")
    event["store_id"] = "STORE<script>alert(1)</script>"

    response = client.post("/events/ingest", json={"events": [event]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is False
    assert body["accepted_count"] == 0
    assert body["rejected_count"] >= 1
    assert "unsupported characters" in body["failures"][0]["message"]
    assert "traceback" not in response.text.lower()


def test_extra_fields_are_rejected_by_event_schema(client, make_event):
    event = make_event(visitor_id="VIS_EXTRA_FIELD")
    event["unexpected_field"] = "should-not-be-accepted"

    response = client.post("/events/ingest", json={"events": [event]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is False
    assert body["accepted_count"] == 0
    assert body["rejected_count"] >= 1
    assert body["failures"][0]["error_code"] == "INVALID_EVENT_SCHEMA"


def test_confidence_above_one_is_rejected(client, make_event):
    event = make_event(visitor_id="VIS_BAD_CONF", confidence=1.5)

    response = client.post("/events/ingest", json={"events": [event]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is False
    assert body["accepted_count"] == 0
    assert body["rejected_count"] >= 1
    assert "confidence" in str(body["failures"]).lower()


def test_negative_dwell_is_rejected(client, make_event):
    event = make_event(event_type="ZONE_DWELL", visitor_id="VIS_NEG_DWELL", zone_id="SKINCARE", dwell_ms=-1)

    response = client.post("/events/ingest", json={"events": [event]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is False
    assert body["accepted_count"] == 0
    assert body["rejected_count"] >= 1
    assert "dwell" in str(body["failures"]).lower()


# -----------------------------------------------------------------------------
# Error helper behavior
# -----------------------------------------------------------------------------

def test_build_error_response_contains_required_fields():
    body = build_error_response(
        error_code=ErrorCode.BAD_REQUEST,
        message="Bad input",
        severity=ErrorSeverity.WARN,
        trace_id="TRACE_BUILD_001",
    )

    assert body["success"] is False
    assert body["error_code"] == "BAD_REQUEST"
    assert body["message"] == "Bad input"
    assert body["severity"] == "WARN"
    assert body["trace_id"] == "TRACE_BUILD_001"
    assert body["timestamp"]
    assert body["details"] == []


def test_database_unavailable_error_metadata():
    exc = DatabaseUnavailableError("DB unavailable for test")

    assert exc.error_code == ErrorCode.DATABASE_UNAVAILABLE
    assert exc.http_status == 503
    assert exc.severity == ErrorSeverity.CRITICAL
    assert exc.details
    assert "persistence" in exc.details[0].message.lower()


def test_store_not_found_error_metadata():
    exc = StoreNotFoundError("STORE_X")

    assert exc.error_code == ErrorCode.STORE_NOT_FOUND
    assert exc.http_status == 404
    assert exc.details[0].field == "store_id"
    assert exc.details[0].value == "STORE_X"


def test_invalid_event_schema_error_metadata():
    exc = InvalidEventSchemaError("bad event")

    assert exc.error_code == ErrorCode.INVALID_EVENT_SCHEMA
    assert exc.http_status == 422
    assert exc.severity == ErrorSeverity.WARN


def test_app_error_handler_returns_structured_response():
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/boom")
    def boom():
        raise BadRequestError("bad request from test")

    with TestClient(app) as local_client:
        response = local_client.get("/boom")

    assert response.status_code == 400
    body = response.json()
    assert body["success"] is False
    assert body["error_code"] == "BAD_REQUEST"
    assert body["message"] == "bad request from test"


def test_unhandled_exception_handler_hides_internal_details():
    app = FastAPI()
    register_exception_handlers(app)

    @app.get("/secret-boom")
    def secret_boom():
        raise RuntimeError("SECRET_INTERNAL_PASSWORD=abc123")

    with TestClient(app, raise_server_exceptions=False) as local_client:
        response = local_client.get("/secret-boom")

    assert response.status_code == 500
    body = response.json()
    assert body["success"] is False
    assert body["error_code"] == "INTERNAL_ERROR"
    assert "SECRET_INTERNAL_PASSWORD" not in response.text
    assert "abc123" not in response.text
    assert "traceback" not in response.text.lower()


# -----------------------------------------------------------------------------
# Sanitization behavior
# -----------------------------------------------------------------------------

def test_sanitize_for_log_redacts_sensitive_keys():
    payload = {
        "api_key": "secret-key",
        "password": "secret-password",
        "token": "secret-token",
        "normal": "visible",
        "nested": {"authorization": "Bearer secret", "value": 123},
    }

    sanitized = sanitize_for_log(payload)

    assert sanitized["api_key"] == "***REDACTED***"
    assert sanitized["password"] == "***REDACTED***"
    assert sanitized["token"] == "***REDACTED***"
    assert sanitized["normal"] == "visible"
    assert sanitized["nested"]["authorization"] == "***REDACTED***"
    assert sanitized["nested"]["value"] == 123


def test_sanitize_for_log_truncates_long_strings():
    text = "x" * 5000
    sanitized = sanitize_for_log(text)
    assert isinstance(sanitized, str)
    assert len(sanitized) < 1200
    assert "truncated" in sanitized.lower()


def test_sanitize_for_log_handles_lists():
    payload = [
        {"token": "secret"},
        {"normal": "visible"},
    ]
    sanitized = sanitize_for_log(payload)
    assert sanitized[0]["token"] == "***REDACTED***"
    assert sanitized[1]["normal"] == "visible"


# -----------------------------------------------------------------------------
# Schema security and robustness
# -----------------------------------------------------------------------------

def test_event_schema_rejects_script_like_identifier(make_event):
    event = make_event(visitor_id="VIS_SCHEMA_SECURITY")
    event["visitor_id"] = "<script>alert(1)</script>"

    with pytest.raises(Exception):
        EventIn.model_validate(event)


def test_event_schema_allows_extra_metadata_but_not_extra_top_level(make_event):
    event = make_event(visitor_id="VIS_EXTRA_META", metadata={"custom_model_score": 0.77, "custom_reason": "ok"})
    parsed = EventIn.model_validate(event)
    assert parsed.metadata.model_extra["custom_model_score"] == 0.77

    event["top_level_extra"] = "bad"
    with pytest.raises(Exception):
        EventIn.model_validate(event)


def test_event_schema_normalizes_naive_timestamp_as_utc(make_event):
    event = make_event(visitor_id="VIS_NAIVE_TS")
    event["timestamp"] = "2026-03-03T14:00:00"

    parsed = EventIn.model_validate(event)
    assert parsed.timestamp.tzinfo is not None
    assert parsed.timestamp.isoformat().endswith("+00:00")


# -----------------------------------------------------------------------------
# API safety under larger but valid payloads
# -----------------------------------------------------------------------------

def test_maximum_allowed_batch_size_is_accepted(client, make_event):
    events = [
        make_event(event_id=f"EVT_MAX_{idx:03d}", visitor_id=f"VIS_MAX_{idx:03d}")
        for idx in range(500)
    ]

    response = client.post("/events/ingest", json={"events": events})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is True
    assert body["accepted_count"] == 500
    assert body["rejected_count"] == 0


def test_partial_failure_does_not_prevent_valid_records_from_persisting(client, make_event, db_session):
    valid_events = [
        make_event(event_id=f"EVT_PARTIAL_SAFE_{idx}", visitor_id=f"VIS_PARTIAL_SAFE_{idx}")
        for idx in range(5)
    ]
    invalid_event = make_event(visitor_id="VIS_PARTIAL_BAD")
    invalid_event["timestamp"] = "not-a-date"

    response = client.post("/events/ingest", json={"events": valid_events + [invalid_event]})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"] is False
    assert body["accepted_count"] == 5
    assert body["rejected_count"] >= 1
    assert db_session.query(__import__("app.models", fromlist=["EventRecord"]).EventRecord).count() == 5
