#!/usr/bin/env bash
# =============================================================================
# Store Intelligence Hackathon - Detection Pipeline Runner
# =============================================================================
# Purpose:
#   One-command pipeline entrypoint required by the hackathon submission.
#
# What this script does:
#   1. Resolves project root safely from this script location.
#   2. Ensures runtime folders exist.
#   3. Validates that Python and required modules are available.
#   4. Runs the end-to-end CCTV/layout/POS-aware detection pipeline.
#   5. Writes schema-compliant event JSONL to data/output/events.jsonl by default.
#   6. Writes audit reports:
#        - data/output/video_preflight_report.json
#        - data/output/pipeline_report.json
#        - data/output/layouts/<STORE_ID>_layout.json
#   7. Validates the generated JSONL event file.
#   8. Prints a concise submission-friendly summary.
#
# Dataset expected by this solution:
#   data/
#     pos_transactions.csv
#     sample_events.jsonl
#     Store 1/ or store_1/ or similar:
#       layout.png
#       4 CCTV videos
#     Store 2/ or store_2/ or similar:
#       layout.png
#       4 CCTV videos
#
# Usage examples:
#   bash pipeline/run.sh
#   bash pipeline/run.sh --frame-skip 5
#   bash pipeline/run.sh --max-frames-per-video 300 --synthetic-fallback
#   bash pipeline/run.sh --output data/output/events.jsonl --no-parallel
#
# Notes:
#   - This script does not ingest events into the API by default. That is kept
#     explicit for acceptance testing:
#       curl -X POST http://localhost:8000/events/ingest \
#         -H "Content-Type: application/json" \
#         --data-binary @data/output/events_payload.json
#   - The pipeline writes JSONL. For curl ingestion, use scripts/smoke_test.py or
#     convert JSONL to {"events": [...]} if needed. The API also supports direct
#     JSON array payloads.
# =============================================================================

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

OUTPUT_PATH="${PROJECT_ROOT}/data/output/events.jsonl"
FRAME_SKIP="${DETECTION_FRAME_SKIP:-5}"
MAX_FRAMES_PER_VIDEO=""
PARALLEL_FLAG=""
SYNTHETIC_FALLBACK_FLAG=""
SAMPLE_FALLBACK_FLAG=""
PYTHON_BIN="${PYTHON_BIN:-python}"

print_usage() {
  cat <<'EOF'
Store Intelligence Detection Pipeline Runner

Options:
  --output PATH                 Output JSONL path. Default: data/output/events.jsonl
  --frame-skip N                Process every Nth frame. Default: 5 or DETECTION_FRAME_SKIP env var
  --max-frames-per-video N      Limit frames per video for smoke tests
  --no-parallel                 Disable parallel video processing
  --synthetic-fallback          Use deterministic synthetic detections when motion detection finds none
  --no-sample-fallback          Disable sample_events.jsonl fallback
  --python PATH                 Python executable. Default: python or PYTHON_BIN env var
  -h, --help                    Show this help

Examples:
  bash pipeline/run.sh
  bash pipeline/run.sh --frame-skip 5 --synthetic-fallback
  bash pipeline/run.sh --max-frames-per-video 300
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output)
      OUTPUT_PATH="$2"
      shift 2
      ;;
    --frame-skip)
      FRAME_SKIP="$2"
      shift 2
      ;;
    --max-frames-per-video)
      MAX_FRAMES_PER_VIDEO="$2"
      shift 2
      ;;
    --no-parallel)
      PARALLEL_FLAG="--no-parallel"
      shift
      ;;
    --synthetic-fallback)
      SYNTHETIC_FALLBACK_FLAG="--synthetic-fallback"
      shift
      ;;
    --no-sample-fallback)
      SAMPLE_FALLBACK_FLAG="--no-sample-fallback"
      shift
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    -h|--help)
      print_usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      print_usage
      exit 64
      ;;
  esac
 done

log() {
  printf '[%s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

fail() {
  printf '[%s] [ERROR] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*" >&2
  exit 1
}

validate_positive_int() {
  local name="$1"
  local value="$2"
  if ! [[ "${value}" =~ ^[0-9]+$ ]]; then
    fail "${name} must be a positive integer. Got: ${value}"
  fi
  if [[ "${value}" -lt 1 ]]; then
    fail "${name} must be >= 1. Got: ${value}"
  fi
}

validate_positive_int "--frame-skip" "${FRAME_SKIP}"
if [[ -n "${MAX_FRAMES_PER_VIDEO}" ]]; then
  validate_positive_int "--max-frames-per-video" "${MAX_FRAMES_PER_VIDEO}"
fi

mkdir -p "${PROJECT_ROOT}/data/output" "${PROJECT_ROOT}/data/output/layouts"

log "Project root: ${PROJECT_ROOT}"
log "Output path : ${OUTPUT_PATH}"
log "Frame skip  : ${FRAME_SKIP}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  fail "Python executable not found: ${PYTHON_BIN}. Activate your venv or pass --python."
fi

log "Python      : $(${PYTHON_BIN} --version 2>&1)"

# -----------------------------------------------------------------------------
# Dependency preflight
# -----------------------------------------------------------------------------
log "Running dependency preflight..."
"${PYTHON_BIN}" - <<'PY'
import importlib
import sys

required = [
    "fastapi",
    "pydantic",
    "sqlalchemy",
    "cv2",
    "numpy",
    "PIL",
]
missing = []
for module in required:
    try:
        importlib.import_module(module)
    except Exception as exc:
        missing.append(f"{module}: {exc}")

if missing:
    print("Missing/failed required modules:", file=sys.stderr)
    for item in missing:
        print(f" - {item}", file=sys.stderr)
    print("Install dependencies with: pip install -r requirements.txt", file=sys.stderr)
    raise SystemExit(1)

print("Dependency preflight passed")
PY

# -----------------------------------------------------------------------------
# Dataset inventory preflight. Non-fatal: pipeline has sample/deterministic fallback.
# -----------------------------------------------------------------------------
log "Checking dataset inventory..."
"${PYTHON_BIN}" - <<'PY'
from app.config import settings
import json

inventory = settings.dataset_inventory()
print(json.dumps(inventory, indent=2, ensure_ascii=False))

warnings = []
for store_key in ("store_1", "store_2"):
    store = inventory.get(store_key, {})
    if not store.get("directory_exists"):
        warnings.append(f"{store_key}: store directory not found")
    if not store.get("layout_exists"):
        warnings.append(f"{store_key}: layout.png not found")
    if store.get("video_count") != store.get("expected_video_count"):
        warnings.append(
            f"{store_key}: expected {store.get('expected_video_count')} videos, found {store.get('video_count')}"
        )

if not inventory.get("pos_transactions_csv", {}).get("exists"):
    warnings.append("pos_transactions.csv not found")
if not inventory.get("sample_events_jsonl", {}).get("exists"):
    warnings.append("sample_events.jsonl not found")

if warnings:
    print("Dataset warnings:")
    for warning in warnings:
        print(f" - {warning}")
PY

# -----------------------------------------------------------------------------
# Run detection pipeline
# -----------------------------------------------------------------------------
log "Running detection pipeline..."
PIPELINE_ARGS=(
  -m pipeline.detect
  --output "${OUTPUT_PATH}"
  --frame-skip "${FRAME_SKIP}"
)

if [[ -n "${MAX_FRAMES_PER_VIDEO}" ]]; then
  PIPELINE_ARGS+=(--max-frames-per-video "${MAX_FRAMES_PER_VIDEO}")
fi
if [[ -n "${PARALLEL_FLAG}" ]]; then
  PIPELINE_ARGS+=("${PARALLEL_FLAG}")
fi
if [[ -n "${SYNTHETIC_FALLBACK_FLAG}" ]]; then
  PIPELINE_ARGS+=("${SYNTHETIC_FALLBACK_FLAG}")
fi
if [[ -n "${SAMPLE_FALLBACK_FLAG}" ]]; then
  PIPELINE_ARGS+=("${SAMPLE_FALLBACK_FLAG}")
fi

"${PYTHON_BIN}" "${PIPELINE_ARGS[@]}"

if [[ ! -f "${OUTPUT_PATH}" ]]; then
  fail "Pipeline completed but output file was not created: ${OUTPUT_PATH}"
fi

# -----------------------------------------------------------------------------
# Validate generated JSONL
# -----------------------------------------------------------------------------
log "Validating generated JSONL events..."
"${PYTHON_BIN}" - <<PY
from pathlib import Path
from pipeline.emit import validate_jsonl_file

path = Path(r"${OUTPUT_PATH}")
valid_count, errors = validate_jsonl_file(path)
print(f"Valid events: {valid_count}")
if errors:
    print("Validation errors:")
    for error in errors[:25]:
        print(f" - {error}")
    raise SystemExit(2)
if valid_count <= 0:
    raise SystemExit("No valid events were generated")
PY

# -----------------------------------------------------------------------------
# Create API-friendly JSON array payload as convenience artifact.
# -----------------------------------------------------------------------------
PAYLOAD_PATH="${PROJECT_ROOT}/data/output/events_payload.json"
log "Creating API payload: ${PAYLOAD_PATH}"
"${PYTHON_BIN}" - <<PY
import json
from pathlib import Path

jsonl_path = Path(r"${OUTPUT_PATH}")
payload_path = Path(r"${PAYLOAD_PATH}")
events = []
with jsonl_path.open("r", encoding="utf-8") as handle:
    for line in handle:
        stripped = line.strip()
        if stripped:
            events.append(json.loads(stripped))

payload_path.parent.mkdir(parents=True, exist_ok=True)
payload_path.write_text(json.dumps({"events": events}, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Wrote {len(events)} event(s) to {payload_path}")
PY

# -----------------------------------------------------------------------------
# Final summary
# -----------------------------------------------------------------------------
log "Detection pipeline completed successfully."
cat <<EOF

Generated artifacts:
  Events JSONL       : ${OUTPUT_PATH}
  API payload JSON   : ${PAYLOAD_PATH}
  Pipeline report    : ${PROJECT_ROOT}/data/output/pipeline_report.json
  Video preflight    : ${PROJECT_ROOT}/data/output/video_preflight_report.json
  Layout reports     : ${PROJECT_ROOT}/data/output/layouts/

Next manual API ingest command:
  curl -X POST http://localhost:8000/events/ingest \\
    -H "Content-Type: application/json" \\
    --data-binary @data/output/events_payload.json

Then verify:
  curl http://localhost:8000/stores/STORE_BLR_002/metrics
  curl http://localhost:8000/stores/STORE_BLR_002/funnel
  curl http://localhost:8000/stores/STORE_BLR_002/heatmap
  curl http://localhost:8000/stores/STORE_BLR_002/anomalies
  curl http://localhost:8000/health
EOF
