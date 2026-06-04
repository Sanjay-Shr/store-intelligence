# Store Intelligence Hackathon Solution

## Overview

Store Intelligence is a Python-based retail analytics solution for processing retail store CCTV videos and generating schema-valid store intelligence events. The solution includes a FastAPI application layer, POS transaction utilities, layout utilities, video preflight checks, YOLO-backed detection, identity/session tracking, event emission, JSONL validation, and automated tests.

The production pipeline processes real CCTV videos using Ultralytics YOLO and emits validated JSONL events for downstream analytics.

---

## Verified Results

### Automated Tests

The project has been validated with the following results:

```text
Health pipeline tests: 29 passed
Full pytest suite: 254 passed
```

Commands:

```powershell
pytest tests/test_health_pipeline.py -q
pytest -q
```

### Production YOLO Pipeline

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

Verified output summary:

```text
mode: production_yolo
events_written: 48
validated_events: 48
validation_errors: []
```

Verified event type coverage:

```text
ENTRY: 23
ZONE_ENTER: 15
BILLING_QUEUE_JOIN: 9
ZONE_EXIT: 1
```

Verified fallback audit metadata:

```text
cross_camera_session_carry_forward=True: 25
cross_camera_session_carry_forward=False: 23
```

---

## Project Structure

```text
store-intelligence/
├── app/
├── pipeline/
├── scripts/
├── tests/
├── data/
│   ├── Store 1-.../
│   ├── Store 2-.../
│   ├── pos_transactions.csv
│   └── sample_events.jsonl
├── models/
│   └── yolov8n.pt
├── requirements.txt
├── requirements.lock.txt
├── pytest.ini
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Features

### Video Processing

- Discovers store video files under the `data/` directory.
- Supports common CCTV/video formats:

```text
.mp4
.avi
.mov
.mkv
```

### YOLO-Based Person Detection

- Uses Ultralytics YOLO for person detection.
- Verified model path:

```text
models/yolov8n.pt
```

### Identity and Event Pipeline

The pipeline includes:

- Detection candidate conversion
- Identity lifecycle tracking
- Session assignment
- Event building
- Quality validation
- JSONL output generation
- Payload JSON generation

Supported verified event types:

```text
ENTRY
ZONE_ENTER
ZONE_EXIT
BILLING_QUEUE_JOIN
```

### Health, POS, Layout, Tracker, and Video Utilities

The project includes utilities and tests for:

- Health endpoint validation
- Dataset inventory
- POS CSV import and summary
- Layout resolution and export
- Event emission and JSONL validation
- Multi-object tracker behavior
- Video preflight and metadata reporting
- Deterministic no-data fallback for health/smoke tests

---

## Setup

### 1. Create Python Environment

Use Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Confirm YOLO Model Exists

```powershell
Test-Path models\yolov8n.pt
```

Expected:

```text
True
```

---

## Required Dependencies

The project requires dependencies for FastAPI, database access, testing, video processing, and YOLO inference.

Important runtime dependencies include:

```text
fastapi
uvicorn[standard]
pydantic
pydantic-settings
SQLAlchemy
alembic
opencv-python
numpy
pillow
ultralytics
lap>=0.5.12
pytest
pytest-asyncio
httpx
requests
rich
```

For exact reproducibility, a lock file can be generated with:

```powershell
pip freeze > requirements.lock.txt
```

---

## Running Tests

Run health pipeline tests:

```powershell
pytest tests/test_health_pipeline.py -q
```

Run full test suite:

```powershell
pytest -q
```

Expected verified results:

```text
29 passed
254 passed
```

---

## Running the Production Pipeline

Run the verified YOLO-backed pipeline:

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

Expected key indicators:

```text
mode: production_yolo
validation_errors: []
```

---

## Validating Output

### Validate JSONL

```powershell
python -c "from pipeline.emit import validate_jsonl_file; print(validate_jsonl_file('data/output/events_production_yolo_final_after_detect_env_fix.jsonl'))"
```

Expected verified result:

```text
(48, [])
```

### Count Event Types

```powershell
python -c "import json, collections; p='data/output/events_production_yolo_final_after_detect_env_fix.jsonl'; print(collections.Counter(json.loads(l)['event_type'] for l in open(p,encoding='utf-8') if l.strip()))"
```

Verified result:

```text
Counter({'ENTRY': 23, 'ZONE_ENTER': 15, 'BILLING_QUEUE_JOIN': 9, 'ZONE_EXIT': 1})
```

### Check Cross-Camera Carry-Forward Audit Metadata

```powershell
python -c "import json, collections; p='data/output/events_production_yolo_final_after_detect_env_fix.jsonl'; print(collections.Counter(bool(json.loads(l).get('metadata',{}).get('cross_camera_session_carry_forward')) for l in open(p,encoding='utf-8') if l.strip()))"
```

Verified result:

```text
Counter({True: 25, False: 23})
```

---

## Output Files

Primary verified production outputs:

```text
data/output/events_production_yolo_final_after_detect_env_fix.jsonl
data/output/events_production_yolo_final_after_detect_env_fix_payload.json
```

The JSONL file contains one event per line and is validated by `pipeline.emit.validate_jsonl_file`.

---

## Docker Usage

The project can be run through Docker. The Docker image should contain source code and dependencies. Large runtime assets such as `data/` and `models/` should be mounted as volumes instead of baked into the image.

### Build and Run

```bash
docker compose up --build
```

### Validate Docker Output

```bash
docker compose run --rm store-intelligence python -c "from pipeline.emit import validate_jsonl_file; print(validate_jsonl_file('data/output/events_docker.jsonl'))"
```

---

## Fallback and Audit Policy

The solution uses explicit fallback handling only where required by the hackathon dataset constraints.

### Entry Anchor Fallback

Used when calibrated entry-line crossing is unavailable but a confirmed customer track appears on an entry camera.

Metadata field:

```text
entry_camera_anchor_fallback
```

### Cross-Camera Carry-Forward Fallback

Used because the provided CCTV clips are independent per-camera videos and do not provide persistent global identity across cameras.

Metadata field:

```text
cross_camera_session_carry_forward
```

The fallback decisions are intentionally visible in event metadata and are not hidden from downstream consumers.

---

## Known Limitations

The current verified implementation is suitable for hackathon submission, but it should not be described as a fully calibrated retail analytics platform.

Known limitations:

```text
Store 1 CAM 1 zone emitted 0 events.
Store 2 zone.mp4 emitted 0 events.
No ZONE_DWELL events are present in the latest verified output.
No BILLING_QUEUE_ABANDON events are present in the latest verified output.
Entry anchoring may use fallback when calibrated entry-line crossing is unavailable.
Cross-camera identity uses audited carry-forward fallback, not biometric ReID.
```

---

## Submission Notes

Safe project description:

```text
YOLO-backed store intelligence pipeline with schema-valid event output, production validation, and auditable fallback handling for offline independent CCTV clips.
```

Do not claim:

```text
Fully calibrated biometric cross-camera ReID
Perfect dwell analytics
Complete billing abandonment detection
100% calibrated layout-line crossing
```

---

## Final Verified Readiness

```text
Test stability:              Passed
Production YOLO execution:   Passed
Schema validation:           Passed
Event output generation:     Passed
Fallback audit metadata:     Present
Docker execution:            Supported through Docker Compose
```
