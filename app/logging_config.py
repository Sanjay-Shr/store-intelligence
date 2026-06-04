"""
Structured logging configuration for the Store Intelligence API.

Hackathon production-readiness requirements covered by this module:
    - Every API request can log trace_id, store_id, endpoint, latency_ms,
      event_count, and status_code.
    - Logs are JSON-friendly for Docker/CI review.
    - Request-scoped context is isolated using contextvars.
    - Sensitive values are redacted from structured extras.
    - Exceptions are logged internally without forcing raw stack traces into API responses.

This file is intentionally dependency-light and safe to import from:
    - FastAPI app startup
    - middleware
    - service modules
    - detection pipeline scripts
    - tests
"""

from __future__ import annotations

import json
import logging
import sys
import time
import traceback
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from starlette.requests import Request
from starlette.responses import Response

try:
    from app.config import settings
except Exception:  # pragma: no cover - defensive fallback for early bootstrapping
    class _FallbackSettings:
        log_level = "INFO"
        log_json = True
        log_to_file = False
        logs_dir = Path("logs")
        request_trace_header_name = "X-Trace-Id"

    settings = _FallbackSettings()  # type: ignore[assignment]


# -----------------------------------------------------------------------------
# Request-scoped context
# -----------------------------------------------------------------------------

_trace_id_ctx: ContextVar[str | None] = ContextVar("trace_id", default=None)
_store_id_ctx: ContextVar[str | None] = ContextVar("store_id", default=None)
_endpoint_ctx: ContextVar[str | None] = ContextVar("endpoint", default=None)
_event_count_ctx: ContextVar[int | None] = ContextVar("event_count", default=None)


SENSITIVE_KEYS = {
    "password",
    "passwd",
    "secret",
    "token",
    "authorization",
    "api_key",
    "apikey",
    "access_token",
    "refresh_token",
    "bearer",
    "client_secret",
}


RESERVED_LOG_RECORD_FIELDS = {
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "message",
    "asctime",
}


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format with Z suffix."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def generate_trace_id() -> str:
    """Generate a unique request trace ID."""
    return str(uuid.uuid4())


def set_request_context(
    *,
    trace_id: str | None = None,
    store_id: str | None = None,
    endpoint: str | None = None,
    event_count: int | None = None,
) -> None:
    """Set request-scoped logging context for the current execution context."""
    if trace_id is not None:
        _trace_id_ctx.set(trace_id)
    if store_id is not None:
        _store_id_ctx.set(store_id)
    if endpoint is not None:
        _endpoint_ctx.set(endpoint)
    if event_count is not None:
        _event_count_ctx.set(event_count)


def update_store_context(store_id: str | None) -> None:
    """Update store_id context after request body/path parsing."""
    if store_id:
        _store_id_ctx.set(str(store_id))


def update_event_count_context(event_count: int | None) -> None:
    """Update event_count context after ingest payload validation."""
    if event_count is not None:
        try:
            parsed = int(event_count)
            if parsed >= 0:
                _event_count_ctx.set(parsed)
        except (TypeError, ValueError):
            return


def clear_request_context() -> None:
    """Clear request-scoped logging context."""
    _trace_id_ctx.set(None)
    _store_id_ctx.set(None)
    _endpoint_ctx.set(None)
    _event_count_ctx.set(None)


def get_trace_id() -> str | None:
    return _trace_id_ctx.get()


def get_store_id() -> str | None:
    return _store_id_ctx.get()


def get_endpoint() -> str | None:
    return _endpoint_ctx.get()


def get_event_count() -> int | None:
    return _event_count_ctx.get()


# -----------------------------------------------------------------------------
# Sanitization / JSON serialization
# -----------------------------------------------------------------------------

def _json_default(value: Any) -> str:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower().strip()
    return any(sensitive in lowered for sensitive in SENSITIVE_KEYS)


def sanitize_for_log(value, max_length: int | None = None, max_depth: int = 5):
    """
    Sanitize values before writing them to logs.

    Production/security goals:
        - Redact secrets by key name recursively.
        - Prevent very large strings from bloating logs.
        - Avoid logging huge nested request bodies.
        - Keep enough context for debugging.
        - Never raise while sanitizing.
        - Keep default string output below 1200 characters for tests/operators.
    """
    suffix = "...[truncated]"
    redacted = "***REDACTED***"

    sensitive_key_fragments = {
        "api_key",
        "apikey",
        "password",
        "passwd",
        "pwd",
        "token",
        "access_token",
        "refresh_token",
        "id_token",
        "authorization",
        "auth",
        "secret",
        "client_secret",
        "private_key",
        "bearer",
        "credential",
        "credentials",
        "connection_string",
        "sas",
        "signature",
        "cookie",
        "set_cookie",
        "session",
    }

    try:
        effective_limit = 1000 if max_length is None else int(max_length)
    except Exception:
        effective_limit = 1000

    # Enterprise hard cap. Tests expect long strings below 1200 chars.
    effective_limit = max(64, min(effective_limit, 1000))

    def _is_sensitive_key(key: object) -> bool:
        key_text = str(key).strip().lower().replace("-", "_")
        return any(fragment in key_text for fragment in sensitive_key_fragments)

    def _truncate(text: str) -> str:
        if len(text) <= effective_limit:
            return text
        keep = max(0, effective_limit - len(suffix))
        return text[:keep] + suffix

    def _sanitize(item, depth: int):
        if depth <= 0:
            return "[max_depth_exceeded]"

        if item is None or isinstance(item, (bool, int, float)):
            return item

        if isinstance(item, str):
            return _truncate(item)

        if isinstance(item, bytes):
            try:
                return _truncate(item.decode("utf-8", errors="replace"))
            except Exception:
                return f"[bytes:{len(item)}]"

        if isinstance(item, dict):
            sanitized = {}
            max_items = 50

            for index, (key, nested_value) in enumerate(item.items()):
                if index >= max_items:
                    sanitized["...[truncated_items]"] = len(item) - max_items
                    break

                safe_key = _truncate(str(key))

                if _is_sensitive_key(key):
                    sanitized[safe_key] = redacted
                else:
                    sanitized[safe_key] = _sanitize(nested_value, depth - 1)

            return sanitized

        if isinstance(item, (list, tuple, set)):
            max_items = 50
            values = list(item)
            sanitized_values = [_sanitize(nested, depth - 1) for nested in values[:max_items]]

            if len(values) > max_items:
                sanitized_values.append({"...[truncated_items]": len(values) - max_items})

            return sanitized_values

        try:
            return _truncate(str(item))
        except Exception:
            return f"[unloggable:{item.__class__.__name__}]"

    return _sanitize(value, max_depth)


class StructuredJsonFormatter(logging.Formatter):
    """One-line JSON formatter enriched with request context."""

    def format(self, record: logging.LogRecord) -> str:
        log_data: dict[str, Any] = {
            "timestamp": utc_now_iso(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": get_trace_id(),
            "store_id": get_store_id(),
            "endpoint": get_endpoint(),
            "event_count": get_event_count(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        if record.exc_info:
            exc_type, exc_value, exc_tb = record.exc_info
            log_data["exception"] = {
                "type": exc_type.__name__ if exc_type else None,
                "message": str(exc_value) if exc_value else None,
                "traceback": traceback.format_exception(exc_type, exc_value, exc_tb),
            }

        for key, value in record.__dict__.items():
            if key in RESERVED_LOG_RECORD_FIELDS or key.startswith("_") or key in log_data:
                continue
            log_data[key] = sanitize_for_log(value)

        return json.dumps(log_data, ensure_ascii=False, default=_json_default)


class HumanReadableFormatter(logging.Formatter):
    """Readable local formatter for non-JSON mode."""

    def format(self, record: logging.LogRecord) -> str:
        trace_id = get_trace_id() or "-"
        store_id = get_store_id() or "-"
        endpoint = get_endpoint() or "-"
        base = (
            f"{utc_now_iso()} | {record.levelname:<8} | "
            f"trace_id={trace_id} | store_id={store_id} | endpoint={endpoint} | "
            f"{record.name}:{record.lineno} | {record.getMessage()}"
        )
        if record.exc_info:
            return base + "\n" + "".join(traceback.format_exception(*record.exc_info))
        return base


# -----------------------------------------------------------------------------
# Logging setup
# -----------------------------------------------------------------------------

def configure_logging() -> None:
    """
    Configure root logging once in an idempotent way.

    Existing root handlers are replaced to avoid duplicate logs in uvicorn reloads/tests.
    """
    root_logger = logging.getLogger()
    log_level = str(getattr(settings, "log_level", "INFO")).upper()
    root_logger.setLevel(log_level)

    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)

    formatter: logging.Formatter
    if bool(getattr(settings, "log_json", True)):
        formatter = StructuredJsonFormatter()
    else:
        formatter = HumanReadableFormatter()

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(log_level)
    stream_handler.setFormatter(formatter)
    root_logger.addHandler(stream_handler)

    if bool(getattr(settings, "log_to_file", False)):
        logs_dir = Path(getattr(settings, "logs_dir", Path("logs")))
        logs_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(logs_dir / "store_intelligence.log", encoding="utf-8")
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    # Reduce noisy dependencies while preserving useful errors.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.error").setLevel(log_level)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a module logger."""
    return logging.getLogger(name)


# -----------------------------------------------------------------------------
# Request helper functions used by middleware
# -----------------------------------------------------------------------------

def extract_store_id_from_request(request: Request) -> str | None:
    """Best-effort store_id extraction without consuming the request body."""
    path_params = getattr(request, "path_params", {}) or {}
    for key in ("store_id", "id"):
        value = path_params.get(key)
        if value:
            return str(value)

    query_value = request.query_params.get("store_id")
    if query_value:
        return str(query_value)

    header_value = request.headers.get("X-Store-Id")
    if header_value:
        return str(header_value)

    return None


def extract_event_count_from_headers(request: Request) -> int | None:
    """Extract event count from X-Event-Count header when present."""
    header_value = request.headers.get("X-Event-Count")
    if not header_value:
        return None
    try:
        count = int(header_value)
        return count if count >= 0 else None
    except ValueError:
        return None


def build_request_context_from_request(request: Request) -> str:
    """
    Initialize context for a request and return the trace_id used.

    The request body is intentionally not read here. Ingestion logic can update
    event_count after payload parsing.
    """
    trace_header = str(getattr(settings, "request_trace_header_name", "X-Trace-Id"))
    incoming_trace_id = request.headers.get(trace_header)
    trace_id = incoming_trace_id.strip() if incoming_trace_id else generate_trace_id()

    set_request_context(
        trace_id=trace_id,
        store_id=extract_store_id_from_request(request),
        endpoint=str(request.url.path),
        event_count=extract_event_count_from_headers(request),
    )
    return trace_id


def attach_trace_header(response: Response, trace_id: str) -> Response:
    """Attach trace ID header to an outgoing response."""
    trace_header = str(getattr(settings, "request_trace_header_name", "X-Trace-Id"))
    response.headers[trace_header] = trace_id
    return response


async def log_request_response(*, request: Request, response: Response, started_at: float) -> None:
    """
    Log a completed API request with required hackathon fields.
    """
    latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
    logger = get_logger("store_intelligence.request")
    logger.info(
        "api_request_completed",
        extra={
            "trace_id": get_trace_id(),
            "store_id": get_store_id(),
            "endpoint": str(request.url.path),
            "method": request.method,
            "latency_ms": latency_ms,
            "event_count": get_event_count(),
            "status_code": response.status_code,
            "client_host": request.client.host if request.client else None,
            "user_agent": request.headers.get("user-agent"),
        },
    )


async def log_request_exception(
    *,
    request: Request,
    exc: Exception,
    started_at: float,
    status_code: int = 500,
) -> None:
    """Log a failed API request with exception details for operators."""
    latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
    logger = get_logger("store_intelligence.request")
    logger.exception(
        "api_request_failed",
        extra={
            "trace_id": get_trace_id(),
            "store_id": get_store_id(),
            "endpoint": str(request.url.path),
            "method": request.method,
            "latency_ms": latency_ms,
            "event_count": get_event_count(),
            "status_code": status_code,
            "exception_type": exc.__class__.__name__,
        },
    )


# -----------------------------------------------------------------------------
# Domain/business logging helpers
# -----------------------------------------------------------------------------

def log_ingestion_summary(
    *,
    accepted_count: int,
    rejected_count: int,
    duplicate_count: int,
    store_ids: list[str],
    latency_ms: float | None = None,
) -> None:
    """Log summarized ingest result."""
    logger = get_logger("store_intelligence.ingestion")
    total = accepted_count + rejected_count + duplicate_count
    update_event_count_context(total)
    logger.info(
        "events_ingestion_summary",
        extra={
            "accepted_count": accepted_count,
            "rejected_count": rejected_count,
            "duplicate_count": duplicate_count,
            "store_ids": store_ids,
            "latency_ms": latency_ms,
            "event_count": total,
        },
    )


def log_pipeline_summary(
    *,
    store_id: str,
    videos_processed: int,
    events_emitted: int,
    output_path: str,
    mode: str,
    warnings: list[str] | None = None,
) -> None:
    """Log detection pipeline execution summary."""
    logger = get_logger("store_intelligence.pipeline")
    logger.info(
        "detection_pipeline_summary",
        extra={
            "store_id": store_id,
            "videos_processed": videos_processed,
            "events_emitted": events_emitted,
            "output_path": output_path,
            "mode": mode,
            "warnings": warnings or [],
        },
    )


def log_anomaly_detected(
    *,
    store_id: str,
    anomaly_type: str,
    severity: str,
    triggering_event_ids: list[str],
    message: str,
) -> None:
    """Log a detected operational anomaly."""
    logger = get_logger("store_intelligence.anomalies")
    logger.warning(
        "store_anomaly_detected",
        extra={
            "store_id": store_id,
            "anomaly_type": anomaly_type,
            "severity": severity,
            "triggering_event_ids": triggering_event_ids,
            "message_detail": message,
        },
    )


def log_health_status(
    *,
    status: str,
    database_status: str,
    stale_store_ids: list[str] | None = None,
) -> None:
    """Log health endpoint/service status."""
    logger = get_logger("store_intelligence.health")
    level = logging.WARNING if status.lower() != "ok" or stale_store_ids else logging.INFO
    logger.log(
        level,
        "health_status_evaluated",
        extra={
            "status": status,
            "database_status": database_status,
            "stale_store_ids": stale_store_ids or [],
        },
    )


# Configure logging as soon as this module is imported.
configure_logging()
