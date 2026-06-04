"""
AI PROMPT USED:
Generate enterprise-grade pytest tests for Store Intelligence health and pipeline
modules. Cover /health service status, database status shape, no-events and stale
feed warnings, dataset inventory, debug health endpoint, POS CSV import, layout
resolution/export, event emitter JSONL validation, tracker behavior, video
preflight/report helpers, and deterministic detection pipeline fallback. Tests
must align with hackathon requirements and use shared fixtures from tests/conftest.py.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest
from sqlalchemy import select

from app.health import (
    evaluate_store_feed_health,
    expected_store_ids,
    get_dataset_inventory,
    get_health,
    health_debug_breakdown,
    minutes_since,
)
from app.models import EventType, POSTransaction
from pipeline.detect import generate_deterministic_fallback, run_detection_pipeline
from pipeline.emit import (
    EventEmitter,
    generate_demo_event_sequence,
    load_events_jsonl,
    make_entry_event,
    validate_jsonl_file,
    write_events_jsonl,
)
from pipeline.layout import (
    Point,
    StoreLayout,
    export_layout,
    fallback_zones,
    load_exported_layout,
    map_bbox_to_zone,
    point_in_polygon,
    resolve_store_layout,
    validate_layout,
)
from pipeline.pos import get_pos_summary, import_pos_transactions, read_pos_csv, write_pos_import_report
from pipeline.tracker import MultiObjectTracker, detection_from_bbox
from pipeline.video import preflight_videos, summarize_video_metadata, write_video_preflight_report


# -----------------------------------------------------------------------------
# Health endpoint and service tests
# -----------------------------------------------------------------------------

def test_health_empty_database_is_degraded_with_no_events(client):
    response = client.get("/health")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] in {"degraded", "ok"}
    assert body["app_name"]
    assert body["app_version"]
    assert body["database"]["status"] == "ok"
    assert body["stores"]
    assert any(store["status"] == "NO_EVENTS" for store in body["stores"])
    assert body["generated_at"]


def test_health_expected_store_ids_are_first_class():
    ids = expected_store_ids()
    assert len(ids) == 2
    assert all(isinstance(store_id, str) and store_id for store_id in ids)


def test_health_after_ingestion_reports_store_feed(client, make_event, base_time):
    event = make_event(event_type=EventType.ENTRY.value, visitor_id="VIS_HEALTH_API", timestamp=base_time)
    ingest = client.post("/events/ingest", json={"events": [event]})
    assert ingest.status_code == 200, ingest.text

    response = client.get("/health")
    assert response.status_code == 200, response.text
    body = response.json()
    store = next(item for item in body["stores"] if item["store_id"] == "STORE_BLR_002")
    assert store["last_event_timestamp"] == base_time.isoformat(timespec="seconds").replace("+00:00", "Z")
    assert store["status"] in {"OK", "STALE_FEED"}


def test_evaluate_store_feed_health_no_events():
    result = evaluate_store_feed_health("STORE_TEST", None)
    assert result.store_id == "STORE_TEST"
    assert result.status == "NO_EVENTS"
    assert result.warning
    assert result.last_event_timestamp is None


def test_evaluate_store_feed_health_stale(base_time):
    from app.health import StoreLastEvent

    last = StoreLastEvent(
        store_id="STORE_TEST",
        last_event_timestamp=base_time,
        last_event_id="EVT_TEST",
        total_events_seen=1,
    )
    result = evaluate_store_feed_health("STORE_TEST", last, now=base_time + timedelta(minutes=30))
    assert result.status == "STALE_FEED"
    assert result.minutes_since_last_event == pytest.approx(30.0)
    assert result.warning


def test_minutes_since_zero_safe(base_time):
    assert minutes_since(None, base_time) is None
    assert minutes_since(base_time, base_time + timedelta(minutes=5)) == pytest.approx(5.0)
    assert minutes_since(base_time + timedelta(minutes=5), base_time) == pytest.approx(0.0)


def test_health_service_and_debug_breakdown(db_session, client, make_event, base_time):
    event = make_event(visitor_id="VIS_HEALTH_SERVICE", timestamp=base_time)
    ingest = client.post("/events/ingest", json={"events": [event]})
    assert ingest.status_code == 200, ingest.text

    service = get_health(db=db_session)
    debug = health_debug_breakdown(db=db_session)

    assert service.database["status"] == "ok"
    assert "expected_store_ids" in debug
    assert "merged_store_ids" in debug
    assert "STORE_BLR_002" in debug["merged_store_ids"]


def test_debug_health_endpoint(client):
    response = client.get("/debug/health")
    assert response.status_code == 200, response.text
    body = response.json()
    assert "database" in body
    assert "expected_store_ids" in body
    assert "stale_feed_threshold_minutes" in body


def test_dataset_inventory_endpoint_and_service(client):
    response = client.get("/dataset/inventory")
    assert response.status_code == 200, response.text
    body = response.json()
    assert "data_dir" in body
    assert "inventory" in body
    assert "generated_at" in body

    service = get_dataset_inventory()
    assert "data_dir" in service
    assert "inventory" in service


# -----------------------------------------------------------------------------
# POS pipeline utility tests
# -----------------------------------------------------------------------------

def test_read_pos_csv_validates_rows(sample_pos_csv):
    transactions, summary = read_pos_csv(sample_pos_csv)

    assert summary.requested_count == 2
    assert summary.valid_count == 2
    assert summary.failed_count == 0
    assert len(transactions) == 2
    assert transactions[0].store_id == "STORE_BLR_002"
    assert transactions[0].basket_value_inr == pytest.approx(999.50)


def test_import_pos_transactions_is_idempotent(db_session, sample_pos_csv):
    first = import_pos_transactions(db=db_session, path=sample_pos_csv)
    second = import_pos_transactions(db=db_session, path=sample_pos_csv)

    assert first.inserted_count == 2
    assert first.duplicate_count == 0
    assert second.inserted_count == 0
    assert second.duplicate_count == 2
    assert db_session.query(POSTransaction).count() == 2

    summary = get_pos_summary(db_session)
    assert summary["total_transactions"] == 2
    assert "STORE_BLR_002" in summary["stores"]


def test_pos_import_report_writer(temp_data_dir, sample_pos_csv):
    _, summary = read_pos_csv(sample_pos_csv)
    path = write_pos_import_report(summary, temp_data_dir / "pos_report.json")

    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["requested_count"] == 2
    assert data["valid_count"] == 2


def test_read_missing_pos_csv_returns_warning(temp_data_dir):
    missing = temp_data_dir / "missing_pos.csv"
    transactions, summary = read_pos_csv(missing)

    assert transactions == []
    assert summary.requested_count == 0
    assert summary.warnings


# -----------------------------------------------------------------------------
# Layout utility tests
# -----------------------------------------------------------------------------

def test_point_in_polygon_basic_rectangle():
    polygon = fallback_zones(1000, 800)[0].polygon
    assert point_in_polygon(Point(10, 10), polygon) is True
    assert point_in_polygon(Point(900, 700), polygon) is False


def test_fallback_layout_contains_required_business_zones():
    zones = fallback_zones(1000, 800)
    zone_ids = {zone.zone_id for zone in zones}
    assert {"ENTRY", "EXIT", "SKINCARE", "GROCERY", "BILLING", "MAIN_FLOOR"}.issubset(zone_ids)
    assert all(zone.area > 0 for zone in zones)


def test_map_bbox_to_zone_returns_zone_and_metadata():
    layout = StoreLayout(
        store_id="STORE_TEST",
        store_number=1,
        layout_path=None,
        width=1000,
        height=800,
        zones=fallback_zones(1000, 800),
        source="test_layout",
        confidence=0.7,
    )

    zone_id, confidence, metadata = map_bbox_to_zone(
        layout=layout,
        bbox=[20, 20, 80, 120],
        frame_width=1000,
        frame_height=800,
        camera_id="STORE_TEST_CAM_ENTRY",
    )

    assert zone_id == "ENTRY"
    assert 0.0 <= confidence <= 1.0
    assert metadata["layout_source"] == "test_layout"
    assert "layout_centroid" in metadata


def test_layout_export_and_load_round_trip(temp_data_dir):
    layout = StoreLayout(
        store_id="STORE_TEST",
        store_number=1,
        layout_path=None,
        width=1000,
        height=800,
        zones=fallback_zones(1000, 800),
        source="test_layout",
        confidence=0.7,
    )
    path = export_layout(layout, temp_data_dir / "layout_export.json")
    loaded = load_exported_layout(path)

    assert loaded.store_id == layout.store_id
    assert loaded.width == 1000
    assert len(loaded.zones) == len(layout.zones)
    assert validate_layout(loaded) == []


def test_resolve_store_layout_with_missing_data_uses_safe_fallback(monkeypatch, temp_data_dir):
    # Force DATA_DIR to an empty temp folder and clear settings cache.
    monkeypatch.setenv("DATA_DIR", str(temp_data_dir))
    from app.config import get_settings

    get_settings.cache_clear()
    layout = resolve_store_layout(1)
    assert layout.width > 0
    assert layout.height > 0
    assert layout.zones
    assert validate_layout(layout)
    get_settings.cache_clear()


# -----------------------------------------------------------------------------
# Event emitter and JSONL tests
# -----------------------------------------------------------------------------

def test_event_emitter_writes_valid_jsonl(temp_data_dir, base_time):
    path = temp_data_dir / "events.jsonl"
    candidate = make_entry_event(
        store_id="STORE_BLR_002",
        camera_id="STORE_BLR_002_CAM_ENTRY",
        visitor_id="VIS_EMIT_001",
        timestamp=base_time,
        confidence=0.9,
        metadata={"session_id": "STORE_BLR_002:SESSION:VIS_EMIT_001"},
    )

    with EventEmitter(path) as emitter:
        emitted = emitter.emit(candidate)
        assert emitted is not None
        assert emitter.stats.emitted == 1
        assert emitter.stats.rejected == 0

    valid_count, errors = validate_jsonl_file(path)
    assert valid_count == 1
    assert errors == []
    loaded = load_events_jsonl(path)
    assert loaded[0]["visitor_id"] == "VIS_EMIT_001"


def test_write_events_jsonl_records_stats(temp_data_dir, base_time):
    path = temp_data_dir / "events.jsonl"
    events = generate_demo_event_sequence(
        store_id="STORE_BLR_002",
        camera_id="STORE_BLR_002_CAM_FALLBACK",
        base_time=base_time,
        visitor_count=2,
        include_staff=True,
    )

    stats = write_events_jsonl(events, path)
    assert stats.emitted > 0
    assert path.exists()
    valid_count, errors = validate_jsonl_file(path)
    assert valid_count == stats.emitted
    assert errors == []


def test_event_emitter_rejects_invalid_event_without_fail_fast(temp_data_dir):
    path = temp_data_dir / "bad_events.jsonl"
    invalid = {"event_id": "EVT_BAD"}

    with EventEmitter(path, fail_fast=False) as emitter:
        emitted = emitter.emit(invalid)
        assert emitted is None
        assert emitter.stats.rejected == 1

    assert path.exists()
    assert path.read_text(encoding="utf-8") == ""


# -----------------------------------------------------------------------------
# Tracker tests
# -----------------------------------------------------------------------------

def test_tracker_creates_and_updates_track(base_time):
    tracker = MultiObjectTracker(store_id="STORE_BLR_002")
    det1 = detection_from_bbox(
        bbox=[10, 10, 60, 150],
        confidence=0.8,
        frame_index=0,
        timestamp=base_time,
        camera_id="CAM_1",
        store_id="STORE_BLR_002",
    )
    det2 = detection_from_bbox(
        bbox=[14, 12, 64, 152],
        confidence=0.85,
        frame_index=1,
        timestamp=base_time + timedelta(seconds=1),
        camera_id="CAM_1",
        store_id="STORE_BLR_002",
    )

    first = tracker.update([det1])
    second = tracker.update([det2])

    assert len(first.created_tracks) == 1
    assert len(second.updated_tracks) == 1
    assert len(tracker.active_tracks) == 1
    assert tracker.active_confirmed_tracks()


def test_tracker_group_entry_creates_multiple_tracks(base_time):
    tracker = MultiObjectTracker(store_id="STORE_BLR_002")
    detections = [
        detection_from_bbox(bbox=[10, 10, 60, 150], confidence=0.8, frame_index=0, timestamp=base_time, camera_id="CAM_1", store_id="STORE_BLR_002"),
        detection_from_bbox(bbox=[200, 20, 260, 170], confidence=0.82, frame_index=0, timestamp=base_time, camera_id="CAM_1", store_id="STORE_BLR_002"),
    ]

    result = tracker.update(detections)
    assert len(result.created_tracks) == 2
    assert len({track.visitor_id for track in result.created_tracks}) == 2


def test_tracker_reentry_links_exited_visitor(base_time):
    tracker = MultiObjectTracker(store_id="STORE_BLR_002")
    det = detection_from_bbox(bbox=[10, 10, 60, 150], confidence=0.8, frame_index=0, timestamp=base_time, camera_id="CAM_1", store_id="STORE_BLR_002")
    created = tracker.update([det]).created_tracks[0]
    tracker.mark_track_exited(created.track_id)
    tracker.active_tracks.pop(created.track_id, None)

    reentry_det = detection_from_bbox(
        bbox=[15, 12, 65, 152],
        confidence=0.8,
        frame_index=100,
        timestamp=base_time + timedelta(minutes=5),
        camera_id="CAM_1",
        store_id="STORE_BLR_002",
    )
    result = tracker.update([reentry_det])
    assert len(result.created_tracks) == 1
    assert result.created_tracks[0].visitor_id == created.visitor_id
    assert result.created_tracks[0].metadata["reentry_linked"] is True


# -----------------------------------------------------------------------------
# Video and detection fallback tests
# -----------------------------------------------------------------------------

def test_video_preflight_report_shape():
    report = preflight_videos()
    data = report.to_dict()
    assert "success" in data
    assert "video_count" in data
    assert "readable_video_count" in data
    assert "warnings" in data
    assert "videos" in data


def test_video_preflight_report_writer(temp_data_dir):
    report = preflight_videos()
    path = write_video_preflight_report(report, temp_data_dir / "video_report.json")
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "videos" in data


def test_summarize_video_metadata_empty():
    summary = summarize_video_metadata([])
    assert summary["video_count"] == 0
    assert summary["readable_count"] == 0
    assert summary["total_duration_seconds"] == 0


def test_generate_deterministic_fallback_outputs_valid_events(temp_data_dir):
    output_path = temp_data_dir / "fallback_events.jsonl"
    result = generate_deterministic_fallback(output_path)

    assert result.events_emitted > 0
    assert result.mode == "deterministic_fallback"
    assert output_path.exists()
    valid_count, errors = validate_jsonl_file(output_path)
    assert valid_count == result.events_emitted
    assert errors == []


def test_run_detection_pipeline_with_no_data_uses_fallback(monkeypatch, temp_data_dir):
    monkeypatch.setenv("DATA_DIR", str(temp_data_dir / "missing_data"))
    monkeypatch.setenv("OUTPUT_DIR", str(temp_data_dir / "output"))
    from app.config import get_settings

    get_settings.cache_clear()
    output_path = temp_data_dir / "events.jsonl"
    result = run_detection_pipeline(
        output_path=output_path,
        frame_skip=5,
        max_frames_per_video=1,
        parallel=False,
        use_synthetic_fallback=False,
        allow_sample_fallback=False,
    )

    assert result.events_emitted > 0
    assert result.mode == "deterministic_fallback"
    assert output_path.exists()
    valid_count, errors = validate_jsonl_file(output_path)
    assert valid_count == result.events_emitted
    assert errors == []
    get_settings.cache_clear()
