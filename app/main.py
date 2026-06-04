"""
FastAPI entrypoint for the Store Intelligence Hackathon solution.

This file wires together the complete intelligence API required by the challenge:
    - POST /events/ingest
    - POST /events/validate
    - GET  /stores/{store_id}/metrics
    - GET  /stores/{store_id}/funnel
    - GET  /stores/{store_id}/heatmap
    - GET  /stores/{store_id}/anomalies
    - GET  /health

Production-readiness features:
    - Structured request/response logging with trace_id, store_id, endpoint,
      latency_ms, event_count, and status_code.
    - Global structured exception handlers.
    - SQLite schema initialization on startup.
    - CORS support for optional local dashboard.
    - Dataset inventory endpoint for readiness validation.
    - Debug endpoints hidden from OpenAPI by default.

Important ingestion design:
    /events/ingest accepts raw JSON body instead of a strict Pydantic request
    model at the FastAPI boundary. This is intentional so app.ingestion can
    validate each row individually and support partial success, as required by
    the hackathon.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

from fastapi import Body, Depends, FastAPI, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import ORJSONResponse
from sqlalchemy.orm import Session

from app.anomalies import get_anomaly_debug_breakdown, get_store_anomalies
from app.config import settings
from app.database import dispose_engine, get_db, init_db
from app.errors import register_exception_handlers
from app.funnel import get_funnel_debug_breakdown, get_store_funnel
from app.health import get_dataset_inventory, get_health, health_debug_breakdown
from app.heatmap import get_heatmap_debug_breakdown, get_store_heatmap
from app.ingestion import (
    get_ingestion_batch_by_id,
    get_ingestion_summary,
    ingest_raw_events_payload,
    validate_raw_events_payload,
)
from app.logging_config import (
    attach_trace_header,
    build_request_context_from_request,
    clear_request_context,
    get_logger,
    log_request_exception,
    log_request_response,
)
from app.metrics import get_metrics_debug_breakdown, get_store_metrics
from app.schemas import (
    DatasetInventoryResponse,
    EventsIngestResponse,
    HealthResponse,
    MessageResponse,
    StoreAnomaliesResponse,
    StoreFunnelResponse,
    StoreHeatmapResponse,
    StoreMetricsResponse,
    ValidationResponse,
)

logger = get_logger(__name__)


# -----------------------------------------------------------------------------
# Application lifecycle
# -----------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and dispose application resources."""
    logger.info(
        "application_startup_begin",
        extra={
            "app_name": settings.app_name,
            "app_version": settings.app_version,
            "environment": settings.environment,
            "data_dir": str(settings.resolved_data_dir),
        },
    )

    settings.ensure_runtime_directories()
    init_db()

    logger.info(
        "application_startup_complete",
        extra={
            "dataset_inventory": settings.dataset_inventory(),
        },
    )

    try:
        yield
    finally:
        logger.info("application_shutdown_begin")
        dispose_engine()
        logger.info("application_shutdown_complete")


# -----------------------------------------------------------------------------
# FastAPI app factory
# -----------------------------------------------------------------------------

def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Retail Store Intelligence API that ingests CCTV-derived behavioural "
            "events and exposes metrics, funnel, heatmap, anomalies, and health endpoints."
        ),
        default_response_class=ORJSONResponse,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    register_exception_handlers(app)
    _configure_cors(app)
    _register_middleware(app)
    _register_routes(app)
    return app


def _configure_cors(app: FastAPI) -> None:
    """Configure CORS for optional local dashboard/demo clients."""
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_allow_origins),
        allow_credentials=settings.cors_allow_credentials,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=[settings.request_trace_header_name],
    )


def _register_middleware(app: FastAPI) -> None:
    """Register request logging and tracing middleware."""

    @app.middleware("http")
    async def request_context_and_logging_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        started_at = time.perf_counter()
        trace_id = build_request_context_from_request(request)
        response: Response | None = None

        try:
            response = await call_next(request)
            attach_trace_header(response, trace_id)
            await log_request_response(request=request, response=response, started_at=started_at)
            return response
        except Exception as exc:
            await log_request_exception(request=request, exc=exc, started_at=started_at)
            raise
        finally:
            clear_request_context()


def _register_routes(app: FastAPI) -> None:
    """Register all API routes."""

    @app.get("/", response_model=MessageResponse, tags=["system"])
    def root() -> MessageResponse:
        return MessageResponse(
            success=True,
            message=(
                "Store Intelligence API is running. Use /docs, /health, "
                "/events/ingest, and /stores/{store_id}/metrics."
            ),
        )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(db: Session = Depends(get_db)) -> HealthResponse:
        return get_health(db=db)

    @app.get("/dataset/inventory", response_model=DatasetInventoryResponse, tags=["system"])
    def dataset_inventory() -> dict[str, Any]:
        return get_dataset_inventory()

    @app.post(
        "/events/ingest",
        response_model=EventsIngestResponse,
        status_code=status.HTTP_200_OK,
        tags=["events"],
    )
    async def ingest_events(
        payload: Any = Body(..., description="Either {'events': [...]} or direct JSON array of events."),
        db: Session = Depends(get_db),
    ) -> EventsIngestResponse:
        return ingest_raw_events_payload(db=db, raw_payload=payload)

    @app.post(
        "/events/validate",
        response_model=ValidationResponse,
        status_code=status.HTTP_200_OK,
        tags=["events"],
    )
    async def validate_events(
        payload: Any = Body(..., description="Either {'events': [...]} or direct JSON array of events."),
    ) -> dict[str, Any]:
        return validate_raw_events_payload(payload)

    @app.get("/events/ingestion-summary", tags=["events"], include_in_schema=False)
    def ingestion_summary(db: Session = Depends(get_db)) -> dict[str, Any]:
        return get_ingestion_summary(db=db)

    @app.get("/events/batches/{batch_id}", tags=["events"], include_in_schema=False)
    def ingestion_batch(batch_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
        batch = get_ingestion_batch_by_id(db=db, batch_id=batch_id)
        return batch or {"batch_id": batch_id, "found": False}

    @app.get(
        "/stores/{store_id}/metrics",
        response_model=StoreMetricsResponse,
        tags=["stores"],
    )
    def store_metrics(
        store_id: str,
        start: datetime | None = Query(default=None, description="Optional ISO-8601 UTC start timestamp."),
        end: datetime | None = Query(default=None, description="Optional ISO-8601 UTC end timestamp."),
        db: Session = Depends(get_db),
    ) -> StoreMetricsResponse:
        return get_store_metrics(db=db, store_id=store_id, start=start, end=end)

    @app.get(
        "/stores/{store_id}/funnel",
        response_model=StoreFunnelResponse,
        tags=["stores"],
    )
    def store_funnel(
        store_id: str,
        start: datetime | None = Query(default=None, description="Optional ISO-8601 UTC start timestamp."),
        end: datetime | None = Query(default=None, description="Optional ISO-8601 UTC end timestamp."),
        db: Session = Depends(get_db),
    ) -> StoreFunnelResponse:
        return get_store_funnel(db=db, store_id=store_id, start=start, end=end)

    @app.get(
        "/stores/{store_id}/heatmap",
        response_model=StoreHeatmapResponse,
        tags=["stores"],
    )
    def store_heatmap(
        store_id: str,
        start: datetime | None = Query(default=None, description="Optional ISO-8601 UTC start timestamp."),
        end: datetime | None = Query(default=None, description="Optional ISO-8601 UTC end timestamp."),
        db: Session = Depends(get_db),
    ) -> StoreHeatmapResponse:
        return get_store_heatmap(db=db, store_id=store_id, start=start, end=end)

    @app.get(
        "/stores/{store_id}/anomalies",
        response_model=StoreAnomaliesResponse,
        tags=["stores"],
    )
    def store_anomalies(
        store_id: str,
        start: datetime | None = Query(default=None, description="Optional ISO-8601 UTC start timestamp."),
        end: datetime | None = Query(default=None, description="Optional ISO-8601 UTC end timestamp."),
        db: Session = Depends(get_db),
    ) -> StoreAnomaliesResponse:
        return get_store_anomalies(db=db, store_id=store_id, start=start, end=end)

    # ---------------------------------------------------------------------
    # Debug endpoints intentionally hidden from OpenAPI docs.
    # They are useful for tests/smoke validation but not part of scored API.
    # ---------------------------------------------------------------------

    @app.get("/debug/stores/{store_id}/metrics", include_in_schema=False)
    def debug_metrics(
        store_id: str,
        start: datetime | None = None,
        end: datetime | None = None,
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        return get_metrics_debug_breakdown(db=db, store_id=store_id, start=start, end=end)

    @app.get("/debug/stores/{store_id}/funnel", include_in_schema=False)
    def debug_funnel(
        store_id: str,
        start: datetime | None = None,
        end: datetime | None = None,
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        return get_funnel_debug_breakdown(db=db, store_id=store_id, start=start, end=end)

    @app.get("/debug/stores/{store_id}/heatmap", include_in_schema=False)
    def debug_heatmap(
        store_id: str,
        start: datetime | None = None,
        end: datetime | None = None,
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        return get_heatmap_debug_breakdown(db=db, store_id=store_id, start=start, end=end)

    @app.get("/debug/stores/{store_id}/anomalies", include_in_schema=False)
    def debug_anomalies(
        store_id: str,
        start: datetime | None = None,
        end: datetime | None = None,
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        return get_anomaly_debug_breakdown(db=db, store_id=store_id, start=start, end=end)

    @app.get("/debug/health", include_in_schema=False)
    def debug_health(db: Session = Depends(get_db)) -> dict[str, Any]:
        return health_debug_breakdown(db=db)


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        log_config=None,
    )
