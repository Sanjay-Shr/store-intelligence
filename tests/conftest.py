"""
AI PROMPT USED:
Generate enterprise-grade shared pytest fixtures for a Store Intelligence hackathon
solution. The fixtures must support FastAPI endpoint tests, SQLite isolation,
schema-compliant retail event builders, POS transaction builders, staff-exclusion
cases, re-entry cases, zero-purchase cases, queue events, heatmap zones, anomaly
scenarios, and detection-pipeline validation. Keep fixtures deterministic,
copy-paste ready, and aligned to the challenge requirements.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Generator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import get_settings
from app.database import Base, get_db
from app.main import create_app
from app.models import EventType, POSTransaction


# -----------------------------------------------------------------------------
# Test environment setup
# -----------------------------------------------------------------------------

@pytest.fixture(scope="session", autouse=True)
def test_environment() -> Generator[None, None, None]:
    """
    Configure process-level environment for deterministic tests.

    The application settings are cached, so tests that change env variables should
    clear get_settings cache explicitly. For the standard suite, this autouse
    fixture ensures the default application mode is test-oriented.
    """
    previous_env = {
        "STORE_INTELLIGENCE_ENV": os.environ.get("STORE_INTELLIGENCE_ENV"),
        "DATABASE_URL": os.environ.get("DATABASE_URL"),
        "DATA_DIR": os.environ.get("DATA_DIR"),
    }

    os.environ["STORE_INTELLIGENCE_ENV"] = "test"
    os.environ["DATABASE_URL"] = "sqlite://"

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()

    for key, value in previous_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@pytest.fixture()
def temp_data_dir() -> Generator[Path, None, None]:
    """Temporary data directory for tests requiring files."""
    with tempfile.TemporaryDirectory(prefix="store_intelligence_test_") as tmp:
        yield Path(tmp)


@pytest.fixture()
def test_engine():
    """
    Create an isolated in-memory SQLite engine.

    StaticPool ensures every session sees the same in-memory database during one
    test. This keeps tests fast and independent from local data/store_intelligence.db.
    """
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    Base.metadata.create_all(bind=engine)
    try:
        yield engine
    finally:
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture()
def db_session(test_engine) -> Generator[Session, None, None]:
    """SQLAlchemy session fixture with rollback cleanup."""
    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
        future=True,
    )
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


@pytest.fixture()
def app(db_session: Session):
    """FastAPI app with DB dependency overridden to use the test session."""
    application = create_app()

    def override_get_db() -> Generator[Session, None, None]:
        yield db_session

    application.dependency_overrides[get_db] = override_get_db
    return application


@pytest.fixture()
def client(app) -> Generator[TestClient, None, None]:
    """FastAPI TestClient."""
    with TestClient(app) as test_client:
        yield test_client


# -----------------------------------------------------------------------------
# Time and IDs
# -----------------------------------------------------------------------------

@pytest.fixture()
def base_time() -> datetime:
    """Stable base timestamp used across tests."""
    return datetime(2026, 3, 3, 14, 0, 0, tzinfo=timezone.utc)


def iso_z(value: datetime) -> str:
    """Serialize datetime as ISO-8601 UTC Z string."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def unique_id(prefix: str) -> str:
    """Generate deterministic-safe unique id with an API-safe prefix."""
    return f"{prefix}_{uuid4().hex[:12]}"


# -----------------------------------------------------------------------------
# Event builders
# -----------------------------------------------------------------------------

def event_payload(
    *,
    event_type: str | EventType = EventType.ENTRY.value,
    store_id: str = "STORE_BLR_002",
    camera_id: str = "STORE_BLR_002_CAM_ENTRY_01",
    visitor_id: str = "VIS_TEST_001",
    timestamp: datetime | str | None = None,
    zone_id: str | None = None,
    dwell_ms: int | None = None,
    is_staff: bool = False,
    confidence: float = 0.91,
    metadata: dict[str, Any] | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    """Build one schema-compliant event payload."""
    event_type_value = event_type.value if isinstance(event_type, EventType) else str(event_type)
    ts = timestamp or datetime(2026, 3, 3, 14, 0, 0, tzinfo=timezone.utc)
    if isinstance(ts, datetime):
        ts = iso_z(ts)

    if metadata is None:
        metadata = {}

    payload = {
        "event_id": event_id or unique_id("EVT"),
        "store_id": store_id,
        "camera_id": camera_id,
        "visitor_id": visitor_id,
        "event_type": event_type_value,
        "timestamp": ts,
        "zone_id": zone_id,
        "dwell_ms": dwell_ms,
        "is_staff": is_staff,
        "confidence": confidence,
        "metadata": metadata,
    }

    # Required semantic defaults.
    if event_type_value in {
        EventType.ZONE_ENTER.value,
        EventType.ZONE_EXIT.value,
        EventType.ZONE_DWELL.value,
        EventType.BILLING_QUEUE_JOIN.value,
        EventType.BILLING_QUEUE_ABANDON.value,
    } and payload["zone_id"] is None:
        payload["zone_id"] = "SKINCARE"

    if event_type_value == EventType.ZONE_DWELL.value and payload["dwell_ms"] is None:
        payload["dwell_ms"] = 35_000

    if event_type_value == EventType.BILLING_QUEUE_JOIN.value:
        payload["zone_id"] = payload["zone_id"] or "BILLING"
        payload["metadata"] = {**payload["metadata"], "queue_depth": payload["metadata"].get("queue_depth", 3)}

    if event_type_value == EventType.BILLING_QUEUE_ABANDON.value:
        payload["zone_id"] = payload["zone_id"] or "BILLING"

    return payload


@pytest.fixture()
def make_event(base_time: datetime):
    """Factory fixture for event payloads."""

    def _make_event(**kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("timestamp", base_time)
        return event_payload(**kwargs)

    return _make_event


def visitor_journey(
    *,
    store_id: str = "STORE_BLR_002",
    visitor_id: str = "VIS_TEST_001",
    start: datetime,
    converted: bool = True,
    abandoned: bool = False,
    reentry: bool = False,
    is_staff: bool = False,
    zone_id: str = "SKINCARE",
    billing_zone: str = "BILLING",
    queue_depth: int = 3,
) -> list[dict[str, Any]]:
    """Build realistic visitor journey events."""
    session_id = f"{store_id}:SESSION:{visitor_id}"
    base_metadata = {"session_id": session_id, "source_file": "test", "detector": "pytest"}
    events = [
        event_payload(
            event_type=EventType.ENTRY.value,
            store_id=store_id,
            visitor_id=visitor_id,
            timestamp=start,
            is_staff=is_staff,
            metadata={**base_metadata, "session_seq": 1},
        ),
        event_payload(
            event_type=EventType.ZONE_ENTER.value,
            store_id=store_id,
            visitor_id=visitor_id,
            timestamp=start + timedelta(seconds=10),
            zone_id=zone_id,
            is_staff=is_staff,
            metadata={**base_metadata, "session_seq": 2, "sku_zone": zone_id},
        ),
        event_payload(
            event_type=EventType.ZONE_DWELL.value,
            store_id=store_id,
            visitor_id=visitor_id,
            timestamp=start + timedelta(seconds=45),
            zone_id=zone_id,
            dwell_ms=35_000,
            is_staff=is_staff,
            metadata={**base_metadata, "session_seq": 3, "sku_zone": zone_id},
        ),
    ]

    if converted or abandoned:
        events.append(
            event_payload(
                event_type=EventType.BILLING_QUEUE_JOIN.value,
                store_id=store_id,
                visitor_id=visitor_id,
                timestamp=start + timedelta(minutes=2),
                zone_id=billing_zone,
                is_staff=is_staff,
                metadata={**base_metadata, "session_seq": 4, "sku_zone": billing_zone, "queue_depth": queue_depth},
            )
        )

    if abandoned:
        events.append(
            event_payload(
                event_type=EventType.BILLING_QUEUE_ABANDON.value,
                store_id=store_id,
                visitor_id=visitor_id,
                timestamp=start + timedelta(minutes=3),
                zone_id=billing_zone,
                is_staff=is_staff,
                metadata={**base_metadata, "session_seq": 5, "sku_zone": billing_zone, "queue_depth": max(queue_depth - 1, 0)},
            )
        )

    events.append(
        event_payload(
            event_type=EventType.EXIT.value,
            store_id=store_id,
            visitor_id=visitor_id,
            timestamp=start + timedelta(minutes=4),
            is_staff=is_staff,
            metadata={**base_metadata, "session_seq": 6},
        )
    )

    if reentry:
        events.append(
            event_payload(
                event_type=EventType.REENTRY.value,
                store_id=store_id,
                visitor_id=visitor_id,
                timestamp=start + timedelta(minutes=8),
                is_staff=is_staff,
                metadata={**base_metadata, "session_seq": 7},
            )
        )

    return events


@pytest.fixture()
def make_journey(base_time: datetime):
    """Factory fixture for visitor journeys."""

    def _make_journey(**kwargs: Any) -> list[dict[str, Any]]:
        kwargs.setdefault("start", base_time)
        return visitor_journey(**kwargs)

    return _make_journey


@pytest.fixture()
def valid_event(make_event) -> dict[str, Any]:
    """One valid ENTRY event."""
    return make_event()


@pytest.fixture()
def valid_ingest_payload(valid_event: dict[str, Any]) -> dict[str, Any]:
    """One-event ingest request."""
    return {"events": [valid_event]}


@pytest.fixture()
def multi_event_payload(make_journey, base_time: datetime) -> dict[str, Any]:
    """Multi-visitor payload with customer, abandoned visitor, and staff."""
    events: list[dict[str, Any]] = []
    events.extend(make_journey(visitor_id="VIS_TEST_001", start=base_time, converted=True))
    events.extend(make_journey(visitor_id="VIS_TEST_002", start=base_time + timedelta(minutes=1), abandoned=True))
    events.extend(make_journey(visitor_id="VIS_STAFF_001", start=base_time + timedelta(minutes=2), is_staff=True))
    return {"events": events}


# -----------------------------------------------------------------------------
# POS builders
# -----------------------------------------------------------------------------

def pos_payload(
    *,
    store_id: str = "STORE_BLR_002",
    transaction_id: str | None = None,
    timestamp: datetime | None = None,
    basket_value_inr: float = 999.0,
    source_file: str = "pytest_pos.csv",
) -> dict[str, Any]:
    ts = timestamp or datetime(2026, 3, 3, 14, 3, 0, tzinfo=timezone.utc)
    return {
        "store_id": store_id,
        "transaction_id": transaction_id or unique_id("TXN"),
        "timestamp": ts,
        "basket_value_inr": basket_value_inr,
        "source_file": source_file,
    }


@pytest.fixture()
def make_pos(base_time: datetime):
    """Factory fixture for POS transaction dictionaries."""

    def _make_pos(**kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("timestamp", base_time + timedelta(minutes=3))
        return pos_payload(**kwargs)

    return _make_pos


def insert_pos(db: Session, **kwargs: Any) -> POSTransaction:
    """Insert a POS transaction ORM row."""
    payload = pos_payload(**kwargs)
    row = POSTransaction(**payload)
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


@pytest.fixture()
def add_pos(db_session: Session):
    """Factory fixture to insert POS rows."""

    def _add_pos(**kwargs: Any) -> POSTransaction:
        return insert_pos(db_session, **kwargs)

    return _add_pos


# -----------------------------------------------------------------------------
# API helpers
# -----------------------------------------------------------------------------

def ingest(client: TestClient, events: list[dict[str, Any]] | dict[str, Any]) -> Any:
    """Post events to /events/ingest."""
    payload = events if isinstance(events, dict) else {"events": events}
    return client.post("/events/ingest", json=payload)


@pytest.fixture()
def ingest_events(client: TestClient):
    """Factory fixture for API ingestion."""

    def _ingest_events(events: list[dict[str, Any]] | dict[str, Any]) -> Any:
        return ingest(client, events)

    return _ingest_events


@pytest.fixture()
def seeded_store(client: TestClient, multi_event_payload: dict[str, Any], add_pos, base_time: datetime) -> str:
    """Seed API/database with a realistic store dataset and one POS conversion."""
    response = client.post("/events/ingest", json=multi_event_payload)
    assert response.status_code == 200, response.text
    add_pos(store_id="STORE_BLR_002", transaction_id="TXN_TEST_001", timestamp=base_time + timedelta(minutes=2, seconds=30))
    return "STORE_BLR_002"


# -----------------------------------------------------------------------------
# File helpers for pipeline tests
# -----------------------------------------------------------------------------

@pytest.fixture()
def sample_jsonl_file(temp_data_dir: Path, make_event) -> Path:
    """Create a sample JSONL events file."""
    path = temp_data_dir / "sample_events.jsonl"
    events = [
        make_event(event_type=EventType.ENTRY.value, visitor_id="VIS_JSONL_001"),
        make_event(event_type=EventType.ZONE_ENTER.value, visitor_id="VIS_JSONL_001", zone_id="SKINCARE"),
        make_event(event_type=EventType.ZONE_DWELL.value, visitor_id="VIS_JSONL_001", zone_id="SKINCARE", dwell_ms=35_000),
    ]
    path.write_text("\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8")
    return path


@pytest.fixture()
def sample_pos_csv(temp_data_dir: Path, base_time: datetime) -> Path:
    """Create a sample POS CSV file with canonical headers."""
    path = temp_data_dir / "pos_transactions.csv"
    rows = [
        ["store_id", "transaction_id", "timestamp", "basket_value_inr"],
        ["STORE_BLR_002", "TXN_CSV_001", iso_z(base_time + timedelta(minutes=3)), "999.50"],
        ["STORE_BLR_001", "TXN_CSV_002", iso_z(base_time + timedelta(minutes=4)), "499.00"],
    ]
    path.write_text("\n".join(",".join(row) for row in rows) + "\n", encoding="utf-8")
    return path


@pytest.fixture()
def sample_layout_png(temp_data_dir: Path) -> Path:
    """Create a minimal layout.png for layout tests."""
    from PIL import Image

    path = temp_data_dir / "layout.png"
    image = Image.new("RGB", (1000, 800), color=(255, 255, 255))
    image.save(path)
    return path


# -----------------------------------------------------------------------------
# Assertions
# -----------------------------------------------------------------------------

def assert_success_response(response: Any) -> dict[str, Any]:
    """Assert HTTP 2xx and return JSON."""
    assert 200 <= response.status_code < 300, response.text
    return response.json()


def assert_event_schema(payload: dict[str, Any]) -> None:
    """Basic event schema assertion for tests."""
    required = {
        "event_id",
        "store_id",
        "camera_id",
        "visitor_id",
        "event_type",
        "timestamp",
        "zone_id",
        "dwell_ms",
        "is_staff",
        "confidence",
        "metadata",
    }
    assert required.issubset(payload.keys())
    assert 0.0 <= float(payload["confidence"]) <= 1.0
    assert isinstance(payload["metadata"], dict)


@pytest.fixture()
def assertions():
    """Expose assertion helpers as a fixture."""
    return {
        "success_response": assert_success_response,
        "event_schema": assert_event_schema,
    }
