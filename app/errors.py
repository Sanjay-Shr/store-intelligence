"""
Enterprise-grade error handling for the Store Intelligence API.

Hackathon requirements addressed:
    - Structured error responses for validation and ingestion failures.
    - No raw stack traces returned to clients.
    - Database unavailable errors return HTTP 503 with structured body.
    - Partial success ingestion can report per-record validation failures.
    - All responses include trace_id for debugging and production support.
    - Unknown routes return the same structured JSON error contract as app errors.

This module is used by:
    - app/main.py exception handlers
    - app/ingestion.py partial-success logic
    - app/database.py graceful degradation checks
    - tests validating API behaviour

Important production note:
    AppError is a dataclass with slots=True and also inherits from Exception.
    In this inheritance pattern, zero-argument super() inside __post_init__ can
    raise:
        TypeError: super(type, obj): obj must be an instance or subtype of type

    Therefore AppError.__post_init__ must call:
        Exception.__init__(self, self.message)

    Do not replace it with:
        super().__init__(self.message)

Important routing note:
    FastAPI HTTPException and Starlette HTTPException are not always the same
    runtime type for unknown routes. Unknown route 404 responses are commonly
    raised as starlette.exceptions.HTTPException. Register both so every client
    receives the same structured error shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from fastapi import HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse

from app.logging_config import get_logger, get_trace_id, sanitize_for_log

logger = get_logger(__name__)


class ErrorCode(str, Enum):
    """Stable machine-readable API error codes."""

    VALIDATION_ERROR = "VALIDATION_ERROR"
    BAD_REQUEST = "BAD_REQUEST"
    NOT_FOUND = "NOT_FOUND"
    CONFLICT = "CONFLICT"
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
    UNSUPPORTED_MEDIA_TYPE = "UNSUPPORTED_MEDIA_TYPE"
    DATABASE_UNAVAILABLE = "DATABASE_UNAVAILABLE"
    INGEST_BATCH_TOO_LARGE = "INGEST_BATCH_TOO_LARGE"
    INGEST_PARTIAL_FAILURE = "INGEST_PARTIAL_FAILURE"
    INVALID_EVENT_SCHEMA = "INVALID_EVENT_SCHEMA"
    DUPLICATE_EVENT = "DUPLICATE_EVENT"
    STORE_NOT_FOUND = "STORE_NOT_FOUND"
    DATA_NOT_AVAILABLE = "DATA_NOT_AVAILABLE"
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
    INTERNAL_ERROR = "INTERNAL_ERROR"


class ErrorSeverity(str, Enum):
    """Error severity used for operators and scoring-friendly diagnostics."""

    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class ErrorDetail(BaseModel):
    """Single structured error detail."""

    code: ErrorCode | str = Field(..., description="Machine-readable error code.")
    message: str = Field(..., description="Human-readable error message.")
    field: str | None = Field(default=None, description="Affected field/path if applicable.")
    index: int | None = Field(default=None, description="Input record index for batch errors.")
    value: Any | None = Field(default=None, description="Sanitized rejected value where useful.")
    hint: str | None = Field(default=None, description="Actionable remediation hint.")


class ErrorResponse(BaseModel):
    """Standard API error response body."""

    success: bool = Field(default=False)
    error_code: ErrorCode | str
    message: str
    severity: ErrorSeverity = Field(default=ErrorSeverity.ERROR)
    trace_id: str | None = None
    timestamp: str
    details: list[ErrorDetail] = Field(default_factory=list)


class PartialFailureItem(BaseModel):
    """Per-record failure for batch ingest partial success."""

    index: int
    event_id: str | None = None
    error_code: ErrorCode | str
    message: str
    field: str | None = None
    hint: str | None = None


class PartialSuccessResponse(BaseModel):
    """Generic partial-success response shape for ingestion."""

    success: bool
    accepted_count: int
    rejected_count: int
    duplicate_count: int = 0
    trace_id: str | None = None
    failures: list[PartialFailureItem] = Field(default_factory=list)


@dataclass(slots=True)
class AppError(Exception):
    """
    Application exception carrying structured response metadata.

    Args:
        message: Client-safe error message.
        error_code: Stable machine-readable error code.
        http_status: HTTP status code.
        severity: Operator severity.
        details: Optional structured details.
        original_error: Internal exception, logged but not exposed.
    """

    message: str
    error_code: ErrorCode = ErrorCode.INTERNAL_ERROR
    http_status: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    severity: ErrorSeverity = ErrorSeverity.ERROR
    details: list[ErrorDetail] = field(default_factory=list)
    original_error: Exception | None = None

    def __post_init__(self) -> None:
        """
        Initialize Exception safely.

        Do not use zero-argument super() here because dataclass(slots=True)
        combined with Exception inheritance can break under Python 3.11.
        """
        Exception.__init__(self, self.message)


class BadRequestError(AppError):
    def __init__(self, message: str, details: list[ErrorDetail] | None = None) -> None:
        super().__init__(
            message=message,
            error_code=ErrorCode.BAD_REQUEST,
            http_status=status.HTTP_400_BAD_REQUEST,
            severity=ErrorSeverity.WARN,
            details=details or [],
        )


class NotFoundError(AppError):
    def __init__(self, message: str, details: list[ErrorDetail] | None = None) -> None:
        super().__init__(
            message=message,
            error_code=ErrorCode.NOT_FOUND,
            http_status=status.HTTP_404_NOT_FOUND,
            severity=ErrorSeverity.INFO,
            details=details or [],
        )


class StoreNotFoundError(AppError):
    def __init__(self, store_id: str) -> None:
        super().__init__(
            message=f"Store '{store_id}' was not found or has no ingested events.",
            error_code=ErrorCode.STORE_NOT_FOUND,
            http_status=status.HTTP_404_NOT_FOUND,
            severity=ErrorSeverity.INFO,
            details=[
                ErrorDetail(
                    code=ErrorCode.STORE_NOT_FOUND,
                    message="No records found for requested store.",
                    field="store_id",
                    value=sanitize_for_log(store_id),
                    hint="Ingest events for this store first or verify the store_id.",
                )
            ],
        )


class ConflictError(AppError):
    def __init__(self, message: str, details: list[ErrorDetail] | None = None) -> None:
        super().__init__(
            message=message,
            error_code=ErrorCode.CONFLICT,
            http_status=status.HTTP_409_CONFLICT,
            severity=ErrorSeverity.WARN,
            details=details or [],
        )


class DatabaseUnavailableError(AppError):
    def __init__(self, message: str = "Database is unavailable.", original_error: Exception | None = None) -> None:
        super().__init__(
            message=message,
            error_code=ErrorCode.DATABASE_UNAVAILABLE,
            http_status=status.HTTP_503_SERVICE_UNAVAILABLE,
            severity=ErrorSeverity.CRITICAL,
            details=[
                ErrorDetail(
                    code=ErrorCode.DATABASE_UNAVAILABLE,
                    message="The persistence layer could not be reached or queried.",
                    hint="Check SQLite file path, permissions, container volume, and application logs.",
                )
            ],
            original_error=original_error,
        )


class ServiceUnavailableError(AppError):
    def __init__(self, message: str, original_error: Exception | None = None) -> None:
        super().__init__(
            message=message,
            error_code=ErrorCode.SERVICE_UNAVAILABLE,
            http_status=status.HTTP_503_SERVICE_UNAVAILABLE,
            severity=ErrorSeverity.ERROR,
            original_error=original_error,
        )


class IngestBatchTooLargeError(AppError):
    def __init__(self, actual_count: int, max_count: int) -> None:
        super().__init__(
            message=f"Ingest batch contains {actual_count} events; maximum allowed is {max_count}.",
            error_code=ErrorCode.INGEST_BATCH_TOO_LARGE,
            http_status=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            severity=ErrorSeverity.WARN,
            details=[
                ErrorDetail(
                    code=ErrorCode.INGEST_BATCH_TOO_LARGE,
                    message="Batch size exceeds endpoint limit.",
                    field="events",
                    value=actual_count,
                    hint=f"Split the request into batches of at most {max_count} events.",
                )
            ],
        )


class InvalidEventSchemaError(AppError):
    def __init__(self, message: str, details: list[ErrorDetail] | None = None) -> None:
        super().__init__(
            message=message,
            error_code=ErrorCode.INVALID_EVENT_SCHEMA,
            http_status=status.HTTP_422_UNPROCESSABLE_ENTITY,
            severity=ErrorSeverity.WARN,
            details=details or [],
        )


def utc_timestamp() -> str:
    """Return current UTC timestamp for error responses."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def current_trace_id() -> str | None:
    """Return current trace id if available."""
    return get_trace_id()


def build_error_response(
    *,
    error_code: ErrorCode | str,
    message: str,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    details: list[ErrorDetail] | None = None,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """Build a serializable standard error response."""
    response = ErrorResponse(
        success=False,
        error_code=error_code,
        message=message,
        severity=severity,
        trace_id=trace_id if trace_id is not None else current_trace_id(),
        timestamp=utc_timestamp(),
        details=details or [],
    )
    return response.model_dump(mode="json")


def json_error_response(
    *,
    http_status: int,
    error_code: ErrorCode | str,
    message: str,
    severity: ErrorSeverity = ErrorSeverity.ERROR,
    details: list[ErrorDetail] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Create a Starlette JSONResponse for a structured error."""
    body = build_error_response(
        error_code=error_code,
        message=message,
        severity=severity,
        details=details,
    )
    return JSONResponse(status_code=http_status, content=body, headers=headers)


def error_detail_from_validation_error(error: dict[str, Any], index: int | None = None) -> ErrorDetail:
    """Convert FastAPI/Pydantic validation error dict to ErrorDetail."""
    loc = error.get("loc", [])
    field_path = ".".join(str(part) for part in loc if part not in {"body", "query", "path"})
    message = str(error.get("msg", "Invalid value."))
    rejected_input = error.get("input")

    return ErrorDetail(
        code=ErrorCode.VALIDATION_ERROR,
        message=message,
        field=field_path or None,
        index=index,
        value=sanitize_for_log(rejected_input),
        hint="Check the required event schema, field type, enum value, timestamp format, and metadata shape.",
    )


def build_partial_failure(
    *,
    index: int,
    error_code: ErrorCode | str,
    message: str,
    event_id: str | None = None,
    field: str | None = None,
    hint: str | None = None,
) -> PartialFailureItem:
    """Create one partial-ingest failure item."""
    return PartialFailureItem(
        index=index,
        event_id=event_id,
        error_code=error_code,
        message=message,
        field=field,
        hint=hint,
    )


def build_partial_success_response(
    *,
    accepted_count: int,
    rejected_count: int,
    duplicate_count: int = 0,
    failures: list[PartialFailureItem] | None = None,
) -> dict[str, Any]:
    """Build ingestion partial/full success response."""
    response = PartialSuccessResponse(
        success=rejected_count == 0,
        accepted_count=accepted_count,
        rejected_count=rejected_count,
        duplicate_count=duplicate_count,
        trace_id=current_trace_id(),
        failures=failures or [],
    )
    return response.model_dump(mode="json")


async def app_error_handler(_: Request, exc: AppError) -> JSONResponse:
    """Handle AppError consistently."""
    if exc.original_error:
        logger.exception(
            "application_error_with_original_exception",
            extra={
                "error_code": exc.error_code,
                "http_status": exc.http_status,
                "severity": exc.severity,
            },
            exc_info=exc.original_error,
        )
    else:
        log_method = logger.warning if exc.http_status < 500 else logger.error
        log_method(
            "application_error",
            extra={
                "error_code": exc.error_code,
                "http_status": exc.http_status,
                "severity": exc.severity,
                "details": [detail.model_dump(mode="json") for detail in exc.details],
            },
        )

    return json_error_response(
        http_status=exc.http_status,
        error_code=exc.error_code,
        message=exc.message,
        severity=exc.severity,
        details=exc.details,
    )


async def http_exception_handler(_: Request, exc: HTTPException | StarletteHTTPException) -> JSONResponse:
    """Convert FastAPI/Starlette HTTPException to standard error response."""
    detail = exc.detail
    message = detail if isinstance(detail, str) else "HTTP request failed."
    status_code = int(exc.status_code)

    if status_code == status.HTTP_404_NOT_FOUND:
        error_code = ErrorCode.NOT_FOUND
        severity = ErrorSeverity.INFO
    elif status_code == status.HTTP_409_CONFLICT:
        error_code = ErrorCode.CONFLICT
        severity = ErrorSeverity.WARN
    elif status_code == status.HTTP_413_REQUEST_ENTITY_TOO_LARGE:
        error_code = ErrorCode.PAYLOAD_TOO_LARGE
        severity = ErrorSeverity.WARN
    elif status_code == status.HTTP_415_UNSUPPORTED_MEDIA_TYPE:
        error_code = ErrorCode.UNSUPPORTED_MEDIA_TYPE
        severity = ErrorSeverity.WARN
    elif status_code >= 500:
        error_code = ErrorCode.INTERNAL_ERROR
        severity = ErrorSeverity.ERROR
    else:
        error_code = ErrorCode.BAD_REQUEST
        severity = ErrorSeverity.WARN

    logger.warning(
        "http_exception",
        extra={
            "error_code": error_code,
            "http_status": status_code,
            "detail": sanitize_for_log(detail),
        },
    )

    return json_error_response(
        http_status=status_code,
        error_code=error_code,
        message=message,
        severity=severity,
        headers=getattr(exc, "headers", None),
    )


async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    """Handle request validation errors in a structured way."""
    details = [error_detail_from_validation_error(error) for error in exc.errors()]
    logger.warning(
        "request_validation_error",
        extra={
            "error_count": len(details),
            "details": [detail.model_dump(mode="json") for detail in details],
        },
    )
    return json_error_response(
        http_status=status.HTTP_422_UNPROCESSABLE_ENTITY,
        error_code=ErrorCode.VALIDATION_ERROR,
        message="Request validation failed.",
        severity=ErrorSeverity.WARN,
        details=details,
    )


async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    """
    Last-resort exception handler.

    The real exception is logged for operators. The client receives a stable,
    non-sensitive response with trace_id.
    """
    logger.exception(
        "unhandled_exception",
        extra={"exception_type": exc.__class__.__name__},
    )
    return json_error_response(
        http_status=status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code=ErrorCode.INTERNAL_ERROR,
        message="An unexpected server error occurred. Use trace_id to inspect logs.",
        severity=ErrorSeverity.ERROR,
    )


def register_exception_handlers(app: Any) -> None:
    """Register all API exception handlers on a FastAPI app instance."""
    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)