# DESIGN.md — Store Intelligence Hackathon Solution

## 1. Purpose

Store Intelligence is a production-style hackathon solution for converting retail CCTV footage and POS data into validated store intelligence events. The solution processes real store videos using a YOLO-backed detection pipeline, links detections into visitor sessions, emits schema-valid JSONL events, and exposes supporting utilities for health checks, layout handling, POS ingestion, video preflight, and automated validation.

The design goal is to provide a practical, auditable pipeline that works on the provided offline hackathon dataset while remaining extensible for stronger production calibration later.

---

## 2. Design Objectives

The solution is designed around the following objectives:

```text
1. Process real CCTV videos, not only synthetic/sample events.
2. Use a detector-backed pipeline for person detection.
3. Generate schema-valid events for downstream analytics.
4. Preserve auditability for fallback decisions.
5. Support health checks, POS utilities, and video preflight reporting.
6. Keep deterministic fallback available only for no-data and test scenarios.
7. Maintain a fully passing automated test suite.
8. Keep Docker execution possible without baking large video/model assets into the image.
```

---

## 3. High-Level Architecture

```text
Input Dataset
│
├── CCTV Videos
│   ├── Store 1 videos
│   └── Store 2 videos
│
├── POS Transactions
│   └── pos_transactions.csv
│
├── Layout / inferred calibration
│
└── Optional sample event data

        │
        ▼
Video Discovery and Camera Role Inference
        │
        ▼
YOLO Person Detection
        │
        ▼
Detection Candidate Conversion
        │
        ▼
Identity Lifecycle and Track Confirmation
        │
        ▼
Session Assignment
        │
        ▼
Event Builder
        │
        ▼
Quality Validation
        │
        ▼
JSONL + Payload JSON Output
```

---

## 4. Main Components

### 4.1 FastAPI Application Layer

The `app/` package contains application-level health, configuration, model, and API logic.

Responsibilities include:

```text
- Health endpoint support
- Dataset inventory reporting
- Database status reporting
- Event ingestion support
- POS persistence models
```

The health pipeline is validated through automated tests and supports degraded/no-event states.

---

### 4.2 Detection Pipeline

The detection pipeline is responsible for discovering store videos, reading frames, running person detection, converting detections into identity candidates, and processing each frame through the identity layer.

Primary entrypoint:

```text
scripts.run_pipeline
```

Important options:

```text
--data-dir
--output
--payload-output
--frame-skip
--max-frames-per-video
--model-path
--detector-backend
--detector-confidence
```

Verified production command:

```powershell
python -m scripts.run_pipeline `
  --data-dir data `
  --output data/output/events_production_yolo_final_after_detect_env_fix.jsonl `
  --payload-output data/output/events_production_yolo_final_after_detect_env_fix_payload.json `
  --frame-skip 1 `
  --max-frames-per-video 300 `
  --model-path models/yolov8n.pt `
  --detector-backend ultralytics `
  --detector-confidence 0.25
```

Verified result:

```text
mode: production_yolo
events_written: 48
validated_events: 48
validation_errors: []
```

---

### 4.3 Person Detector

The production detector uses Ultralytics YOLO. The verified model is:

```text
models/yolov8n.pt
```

The detector output includes:

```text
- Bounding box
- Confidence
- Class label
- Detector metadata
- Detector track id when available
- Optional appearance metadata
```

The system uses YOLO detections as evidence. Final customer events are still passed through identity/session/event validation logic before being emitted.

---

### 4.4 Identity Lifecycle

The identity lifecycle converts detection candidates into confirmed tracks and supports session assignment.

Responsibilities:

```text
- Track creation
- Track confirmation
- Track update
- Candidate association
- Session handoff
- Event eligibility control
```

This layer prevents raw detections from directly becoming business events without validation.

---

### 4.5 Session Assignment

The session layer links confirmed tracks to visitor sessions. In the offline hackathon dataset, each camera video is independent, so cross-camera identity cannot be guaranteed using detector track IDs alone.

For this reason, cross-camera session carry-forward is used as an explicit, auditable fallback when an active entry-created session exists and a non-entry camera track needs to be associated.

Metadata field:

```text
cross_camera_session_carry_forward
```

Verified output:

```text
cross_camera_session_carry_forward=True: 25
cross_camera_session_carry_forward=False: 23
```

---

### 4.6 Event Builder

The event builder generates validated business events from session-linked tracks.

Verified generated event types:

```text
ENTRY
ZONE_ENTER
ZONE_EXIT
BILLING_QUEUE_JOIN
```

Latest verified event coverage:

```text
ENTRY: 23
ZONE_ENTER: 15
BILLING_QUEUE_JOIN: 9
ZONE_EXIT: 1
```

---

### 4.7 Event Emission and Validation

The `pipeline.emit` module handles event writing and validation.

Responsibilities:

```text
- JSONL writing
- Payload JSON writing
- Event schema validation
- EventEmitter compatibility
- Deterministic demo/fallback event support for health tests
```

Primary validation command:

```powershell
python -c "from pipeline.emit import validate_jsonl_file; print(validate_jsonl_file('data/output/events_production_yolo_final_after_detect_env_fix.jsonl'))"
```

Verified result:

```text
(48, [])
```

---

### 4.8 Layout Handling

The layout module supports both production calibration and legacy test compatibility.

Responsibilities:

```text
- Store layout model
- Camera layout model
- Fallback zones
- Layout export/load
- Bounding-box-to-zone mapping
- Point-in-polygon checks
- Store calibration inference from video file names
```

Fallback layout utilities exist for safe no-layout execution and tests.

---

### 4.9 POS Pipeline

The POS utilities support reading and importing POS transaction data.

Responsibilities:

```text
- Read POS CSV
- Validate rows
- Import transactions idempotently
- Generate POS import reports
- Produce POS summaries
```

This allows the system to combine video-derived events and POS transaction context in downstream analytics.

---

### 4.10 Video Preflight

The video module performs safe preflight checks.

Responsibilities:

```text
- Discover video files
- Check readability
- Capture frame count, FPS, width, height, duration
- Write preflight reports
- Summarize metadata
```

The preflight module is designed to fail safely and record warnings instead of crashing when a video cannot be read.

---

## 5. Data Flow

### 5.1 Production Video Flow

```text
1. Discover store video files under data/.
2. Infer store id and camera role from folder/video names.
3. Load YOLO detector.
4. Read frames from each video.
5. Detect person bounding boxes.
6. Convert raw detections to detection candidates.
7. Confirm tracks through identity lifecycle.
8. Assign visitor/session identity.
9. Build events through event builder.
10. Validate events through quality gate.
11. Write JSONL and payload JSON.
12. Validate output file.
```

### 5.2 No-Data / Health-Test Flow

```text
1. Detect missing or empty input data path.
2. Use deterministic fallback mode.
3. Generate schema-valid fallback events.
4. Return explicit mode: deterministic_fallback.
```

Fallback mode is intentionally separate from production YOLO mode.

---

## 6. Output Schema

Each event includes core fields:

```text
event_id
store_id
camera_id
visitor_id
event_type
timestamp
zone_id
dwell_ms
is_staff
confidence
metadata
```

The output file format is JSONL:

```text
one JSON event per line
```

---

## 7. Fallback and Audit Design

Fallbacks are intentionally visible and limited.

### 7.1 Entry Anchor Fallback

Used when a camera is classified as ENTRY, a track is confirmed, but calibrated entry-line crossing is unavailable.

Metadata includes:

```text
entry_camera_anchor_fallback
entry_line_anchor
```

### 7.2 Cross-Camera Carry-Forward

Used because the hackathon CCTV files are independent per-camera clips and do not provide persistent global identity.

Metadata includes:

```text
cross_camera_session_carry_forward
fallback_reason
source_session_id
source_visitor_id
```

The system does not claim biometric ReID.

---

## 8. Testing Design

The test suite validates:

```text
- Health endpoints
- Dataset inventory
- POS utilities
- Layout utilities
- Event emitter behavior
- JSONL validation
- Tracker behavior
- Video preflight
- Deterministic fallback mode
- Production identity components
```

Verified test status:

```text
pytest tests/test_health_pipeline.py -q => 29 passed
pytest -q => 254 passed
```

---

## 9. Docker Design

The Docker design is intended to keep images lightweight.

Recommended design:

```text
- Copy source code into image.
- Install dependencies from requirements.txt.
- Mount data/ as a volume.
- Mount models/ as a volume.
- Do not bake large videos or model files into the image.
```

This prevents large build contexts and keeps runtime assets replaceable.

---

## 10. Known Design Limitations

The current solution is suitable for hackathon submission, but there are known limitations:

```text
- Store 1 CAM 1 zone emitted 0 events.
- Store 2 zone.mp4 emitted 0 events.
- No ZONE_DWELL events in the latest verified output.
- No BILLING_QUEUE_ABANDON events in the latest verified output.
- Entry anchoring may use fallback if calibrated line crossing is unavailable.
- Cross-camera linking uses audited carry-forward fallback, not biometric ReID.
```

These limitations are explicitly documented and represented in event metadata where applicable.

---

## 11. Final Design Position

This solution should be described as:

```text
A YOLO-backed store intelligence pipeline with schema-valid event output, production validation, and auditable fallback handling for offline independent CCTV clips.
```

It should not be described as:

```text
A fully calibrated biometric cross-camera ReID system.
A perfect dwell analytics system.
A complete abandonment detection system.
```
