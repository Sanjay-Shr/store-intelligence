"""
AI PROMPT USED:
Generate an enterprise-grade smoke test script for the Store Intelligence hackathon
solution. The script must validate API readiness, run optional pipeline output
validation, ingest generated events, import POS transactions where possible, and
verify health, metrics, funnel, heatmap, anomalies, OpenAPI, trace IDs, and
structured error behavior. It must be CLI-friendly, deterministic, fail-fast with
clear diagnostics, and suitable for Docker/local acceptance testing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from app.config import settings
from pipeline.emit import validate_jsonl_file


# -----------------------------------------------------------------------------
# Data models
# -----------------------------------------------------------------------------

@dataclass(slots=True)
class CheckResult:
    """One smoke-test check result."""

    name: str
    success: bool
    message: str
    endpoint: str | None = None
    status_code: int | None = None
    latency_ms: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "success": self.success,
            "message": self.message,
            "endpoint": self.endpoint,
            "status_code": self.status_code,
            "latency_ms": self.latency_ms,
            "details": self.details,
        }


@dataclass(slots=True)
class SmokeSummary:
    """Overall smoke-test summary."""

    api_base_url: str
    store_id: str
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return all(check.success for check in self.checks)

    @property
    def passed_count(self) -> int:
        return sum(1 for check in self.checks if check.success)

    @property
    def failed_count(self) -> int:
        return sum(1 for check in self.checks if not check.success)

    def add(self, check: CheckResult) -> None:
        self.checks.append(check)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "api_base_url": self.api_base_url,
            "store_id": self.store_id,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "checks": [check.to_dict() for check in self.checks],
        }


# -----------------------------------------------------------------------------
# HTTP client
# -----------------------------------------------------------------------------

class SmokeClient:
    """Small resilient client for smoke-test requests."""

    def __init__(self, *, api_base_url: str, timeout_seconds: float, trace_id: str) -> None:
        self.api_base_url = api_base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.trace_id = trace_id
        self.session = requests.Session()
        self.session.headers.update({"X-Trace-Id": trace_id})

    def request(self, method: str, endpoint: str, **kwargs: Any) -> tuple[requests.Response | None, float, str | None]:
        url = f"{self.api_base_url}{endpoint}"
        started = time.perf_counter()
        try:
            response = self.session.request(method, url, timeout=self.timeout_seconds, **kwargs)
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            return response, latency_ms, None
        except requests.RequestException as exc:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            return None, latency_ms, str(exc)

    def get_json(self, endpoint: str) -> tuple[dict[str, Any] | None, CheckResult]:
        response, latency_ms, error = self.request("GET", endpoint)
        if response is None:
            return None, CheckResult(
                name=f"GET {endpoint}",
                success=False,
                endpoint=endpoint,
                latency_ms=latency_ms,
                message=error or "request failed",
            )
        try:
            data = response.json()
        except ValueError:
            data = None
        success = response.ok and isinstance(data, dict)
        return data, CheckResult(
            name=f"GET {endpoint}",
            success=success,
            endpoint=endpoint,
            status_code=response.status_code,
            latency_ms=latency_ms,
            message="ok" if success else f"HTTP {response.status_code}: {response.text[:300]}",
            details=data if isinstance(data, dict) else {},
        )

    def post_json(self, endpoint: str, payload: Any) -> tuple[dict[str, Any] | None, CheckResult]:
        response, latency_ms, error = self.request("POST", endpoint, json=payload)
        if response is None:
            return None, CheckResult(
                name=f"POST {endpoint}",
                success=False,
                endpoint=endpoint,
                latency_ms=latency_ms,
                message=error or "request failed",
            )
        try:
            data = response.json()
        except ValueError:
            data = None
        success = response.ok and isinstance(data, dict)
        return data, CheckResult(
            name=f"POST {endpoint}",
            success=success,
            endpoint=endpoint,
            status_code=response.status_code,
            latency_ms=latency_ms,
            message="ok" if success else f"HTTP {response.status_code}: {response.text[:300]}",
            details=data if isinstance(data, dict) else {},
        )


# -----------------------------------------------------------------------------
# Payload helpers
# -----------------------------------------------------------------------------

def read_jsonl_events(path: Path, *, max_events: int | None = None) -> list[dict[str, Any]]:
    """Read JSONL events from file."""
    events: list[dict[str, Any]] = []
    if not path.exists():
        return events
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            events.append(json.loads(stripped))
            if max_events is not None and len(events) >= max_events:
                break
    return events


def read_payload_file(path: Path, *, max_events: int | None = None) -> dict[str, Any] | None:
    """Read either JSON payload or JSONL events as API payload."""
    if not path.exists():
        return None

    if path.suffix.lower() == ".jsonl":
        return {"events": read_jsonl_events(path, max_events=max_events)}

    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        events = data[:max_events] if max_events is not None else data
        return {"events": events}
    if isinstance(data, dict) and isinstance(data.get("events"), list):
        if max_events is not None:
            data = dict(data)
            data["events"] = data["events"][:max_events]
        return data
    return None


def generate_minimal_event_payload(store_id: str) -> dict[str, Any]:
    """Generate tiny valid fallback payload if no event file exists."""
    now = "2026-03-03T14:00:00Z"
    return {
        "events": [
            {
                "event_id": "EVT_SMOKE_MINIMAL_ENTRY",
                "store_id": store_id,
                "camera_id": f"{store_id}_CAM_SMOKE",
                "visitor_id": "VIS_SMOKE_001",
                "event_type": "ENTRY",
                "timestamp": now,
                "zone_id": None,
                "dwell_ms": None,
                "is_staff": False,
                "confidence": 0.91,
                "metadata": {"session_id": f"{store_id}:SESSION:VIS_SMOKE_001", "source_file": "smoke_test"},
            },
            {
                "event_id": "EVT_SMOKE_MINIMAL_ZONE",
                "store_id": store_id,
                "camera_id": f"{store_id}_CAM_SMOKE",
                "visitor_id": "VIS_SMOKE_001",
                "event_type": "ZONE_DWELL",
                "timestamp": "2026-03-03T14:00:40Z",
                "zone_id": "SKINCARE",
                "dwell_ms": 35000,
                "is_staff": False,
                "confidence": 0.89,
                "metadata": {"session_id": f"{store_id}:SESSION:VIS_SMOKE_001", "session_seq": 2, "sku_zone": "SKINCARE", "source_file": "smoke_test"},
            },
            {
                "event_id": "EVT_SMOKE_MINIMAL_QUEUE",
                "store_id": store_id,
                "camera_id": f"{store_id}_CAM_SMOKE",
                "visitor_id": "VIS_SMOKE_001",
                "event_type": "BILLING_QUEUE_JOIN",
                "timestamp": "2026-03-03T14:02:00Z",
                "zone_id": "BILLING",
                "dwell_ms": None,
                "is_staff": False,
                "confidence": 0.88,
                "metadata": {"session_id": f"{store_id}:SESSION:VIS_SMOKE_001", "session_seq": 3, "sku_zone": "BILLING", "queue_depth": 2, "source_file": "smoke_test"},
            },
        ]
    }


# -----------------------------------------------------------------------------
# Checks
# -----------------------------------------------------------------------------

def check_jsonl_validation(events_path: Path) -> CheckResult:
    """Validate JSONL event file if present."""
    if not events_path.exists():
        return CheckResult(
            name="validate generated JSONL",
            success=False,
            message=f"events file not found: {events_path}",
            details={"path": str(events_path)},
        )
    valid_count, errors = validate_jsonl_file(events_path)
    return CheckResult(
        name="validate generated JSONL",
        success=valid_count > 0 and not errors,
        message=f"valid_count={valid_count}, errors={len(errors)}",
        details={"path": str(events_path), "valid_count": valid_count, "errors": errors[:10]},
    )


def check_endpoint_shape(name: str, data: dict[str, Any] | None, required_keys: set[str]) -> CheckResult:
    """Validate required keys are present in endpoint response."""
    if not isinstance(data, dict):
        return CheckResult(name=name, success=False, message="response is not a JSON object")
    missing = sorted(required_keys - set(data.keys()))
    return CheckResult(
        name=name,
        success=not missing,
        message="ok" if not missing else f"missing keys: {missing}",
        details={"missing": missing, "keys": sorted(data.keys())},
    )


def check_trace_echo(client: SmokeClient) -> CheckResult:
    """Check trace ID propagation on root endpoint."""
    response, latency_ms, error = client.request("GET", "/")
    if response is None:
        return CheckResult(name="trace header propagation", success=False, message=error or "request failed", latency_ms=latency_ms)
    returned = response.headers.get("X-Trace-Id")
    return CheckResult(
        name="trace header propagation",
        success=returned == client.trace_id,
        endpoint="/",
        status_code=response.status_code,
        latency_ms=latency_ms,
        message="ok" if returned == client.trace_id else f"expected {client.trace_id}, got {returned}",
        details={"expected": client.trace_id, "actual": returned},
    )


def check_structured_error(client: SmokeClient) -> CheckResult:
    """Check structured error response for invalid request."""
    data, result = client.post_json("/events/ingest", {"items": []})
    if not data:
        result.name = "structured error response"
        return result
    required = {"success", "error_code", "message", "trace_id", "timestamp"}
    missing = required - set(data.keys())
    no_traceback = "traceback" not in json.dumps(data).lower()
    success = result.status_code == 422 and not missing and data.get("success") is False and no_traceback
    return CheckResult(
        name="structured error response",
        success=success,
        endpoint="/events/ingest",
        status_code=result.status_code,
        latency_ms=result.latency_ms,
        message="ok" if success else f"unexpected structured error shape: missing={sorted(missing)}",
        details=data,
    )


def run_smoke_tests(args: argparse.Namespace) -> SmokeSummary:
    """Run all smoke-test checks."""
    trace_id = args.trace_id or f"SMOKE_{int(time.time())}"
    client = SmokeClient(api_base_url=args.api_base_url, timeout_seconds=args.timeout_seconds, trace_id=trace_id)
    summary = SmokeSummary(api_base_url=args.api_base_url.rstrip("/"), store_id=args.store_id)

    # API readiness.
    for endpoint in ("/", "/openapi.json", "/health"):
        data, result = client.get_json(endpoint)
        summary.add(result)

    summary.add(check_trace_echo(client))
    summary.add(check_structured_error(client))

    health_data, _ = client.get_json("/health")
    summary.add(check_endpoint_shape("health response shape", health_data, {"status", "app_name", "app_version", "database", "stores", "generated_at"}))

    # Validate and ingest events.
    events_path = Path(args.events_path).expanduser().resolve()
    if args.validate_events_file:
        summary.add(check_jsonl_validation(events_path))

    payload = read_payload_file(events_path, max_events=args.max_ingest_events)
    if payload is None or not payload.get("events"):
        if args.allow_minimal_payload:
            payload = generate_minimal_event_payload(args.store_id)
            summary.add(CheckResult(name="event payload source", success=True, message="using built-in minimal smoke payload"))
        else:
            summary.add(CheckResult(name="event payload source", success=False, message=f"no usable payload found at {events_path}"))
            return summary
    else:
        summary.add(CheckResult(name="event payload source", success=True, message=f"loaded {len(payload.get('events', []))} event(s)", details={"path": str(events_path)}))

    ingest_data, ingest_result = client.post_json("/events/ingest", payload)
    if ingest_data:
        accepted = int(ingest_data.get("accepted_count", 0) or 0)
        duplicates = int(ingest_data.get("duplicate_count", 0) or 0)
        rejected = int(ingest_data.get("rejected_count", 0) or 0)
        ingest_result.success = ingest_result.success and (accepted + duplicates > 0) and rejected == 0
        ingest_result.message = f"accepted={accepted}, duplicates={duplicates}, rejected={rejected}"
    summary.add(ingest_result)

    # Store intelligence endpoints.
    endpoint_requirements = {
        f"/stores/{args.store_id}/metrics": {"store_id", "unique_visitors", "converted_visitors", "conversion_rate", "avg_dwell_by_zone", "queue_depth", "abandonment_rate", "generated_at"},
        f"/stores/{args.store_id}/funnel": {"store_id", "stages", "session_count", "reentry_count", "staff_sessions_excluded", "generated_at"},
        f"/stores/{args.store_id}/heatmap": {"store_id", "zones", "session_count", "low_confidence", "generated_at"},
        f"/stores/{args.store_id}/anomalies": {"store_id", "anomalies", "active_count", "generated_at"},
    }
    for endpoint, required_keys in endpoint_requirements.items():
        data, result = client.get_json(endpoint)
        summary.add(result)
        summary.add(check_endpoint_shape(f"{endpoint} response shape", data, required_keys))

    # Dataset inventory is useful but not mandatory for API correctness.
    if args.check_dataset_inventory:
        data, result = client.get_json("/dataset/inventory")
        summary.add(result)
        summary.add(check_endpoint_shape("dataset inventory shape", data, {"data_dir", "inventory", "generated_at"}))

    return summary


# -----------------------------------------------------------------------------
# CLI / output
# -----------------------------------------------------------------------------

def print_summary(summary: SmokeSummary) -> None:
    """Print human-readable smoke-test summary."""
    print("\n=== Store Intelligence Smoke Test Summary ===")
    print(f"API Base URL : {summary.api_base_url}")
    print(f"Store ID     : {summary.store_id}")
    print(f"Passed       : {summary.passed_count}")
    print(f"Failed       : {summary.failed_count}")
    print(f"Overall      : {'PASS' if summary.success else 'FAIL'}")
    print("\nChecks:")
    for check in summary.checks:
        icon = "✅" if check.success else "❌"
        latency = f" ({check.latency_ms} ms)" if check.latency_ms is not None else ""
        endpoint = f" [{check.endpoint}]" if check.endpoint else ""
        print(f"  {icon} {check.name}{endpoint}{latency}: {check.message}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke test Store Intelligence API")
    parser.add_argument("--api-base-url", default=settings.api_base_url, help="API base URL")
    parser.add_argument("--store-id", default=settings.default_store_id, help="Store ID to verify")
    parser.add_argument("--events-path", default=str(settings.generated_events_path), help="Path to events JSONL or JSON payload")
    parser.add_argument("--max-ingest-events", type=int, default=None, help="Optionally limit number of events ingested")
    parser.add_argument("--timeout-seconds", type=float, default=10.0, help="HTTP timeout per request")
    parser.add_argument("--trace-id", default=None, help="Trace ID to send in requests")
    parser.add_argument("--json-report", default=str(settings.output_dir / "smoke_test_report.json"), help="Path to write JSON report")
    parser.add_argument("--no-validate-events-file", action="store_true", help="Skip JSONL validation before ingest")
    parser.add_argument("--no-minimal-payload", action="store_true", help="Fail if events file is missing instead of using minimal smoke payload")
    parser.add_argument("--no-dataset-inventory", action="store_true", help="Skip /dataset/inventory check")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    args.validate_events_file = not args.no_validate_events_file
    args.allow_minimal_payload = not args.no_minimal_payload
    args.check_dataset_inventory = not args.no_dataset_inventory

    summary = run_smoke_tests(args)
    print_summary(summary)

    report_path = Path(args.json_report).expanduser().resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nJSON report: {report_path}")

    return 0 if summary.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
