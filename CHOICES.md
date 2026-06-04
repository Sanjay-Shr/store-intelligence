# CHOICE.md — Technical Choices and Rationale

## 1. Purpose

This document explains the key technical choices made for the Store Intelligence hackathon solution. The focus is on why each major design decision was selected, how it supports the hackathon requirements, and what trade-offs were accepted.

---

## 2. Python as the Core Runtime

### Choice

The solution is implemented in Python.

### Rationale

Python was selected because it has strong support for:

```text
- FastAPI backend development
- SQLite and SQLAlchemy persistence
- OpenCV video processing
- Ultralytics YOLO inference
- Pytest automation
- JSONL event processing
- Data validation and scripting
```

Python also allows rapid iteration across API, computer vision, event processing, and test automation within a single stack.

---

## 3. FastAPI for Application Layer

### Choice

FastAPI is used for API and health endpoint support.

### Rationale

FastAPI provides:

```text
- Strong Pydantic integration
- Fast local development
- Built-in OpenAPI support
- Good testability with HTTP clients
- Clean endpoint organization
```

The health pipeline and debug endpoints are validated through automated tests.

---

## 4. SQLAlchemy and SQLite for Persistence

### Choice

SQLAlchemy is used for ORM/database interaction, with SQLite as the lightweight local database.

### Rationale

SQLite is sufficient for hackathon execution and local validation. SQLAlchemy provides a clean migration path to larger relational databases if the solution is extended later.

Benefits:

```text
- Simple local setup
- No external paid service dependency
- Good test isolation
- ORM-based persistence
- Easy migration path
```

---

## 5. YOLO via Ultralytics for Person Detection

### Choice

Ultralytics YOLO is used for person detection. The verified run used:

```text
models/yolov8n.pt
```

### Rationale

YOLO was selected because it is practical for real CCTV person detection and works locally without requiring paid external APIs.

Benefits:

```text
- Real detector-backed video processing
- Local inference
- Fast enough for hackathon-scale testing
- Well-supported model format
- Compatible with OpenCV frame processing
```

### Trade-Off

The verified model is lightweight and practical, but it is not a custom-trained retail model. Better accuracy may be possible with domain-specific training or a larger model.

---

## 6. OpenCV for Video Processing

### Choice

OpenCV is used for video frame reading, video preflight, and fallback motion contour handling.

### Rationale

OpenCV provides reliable local video handling:

```text
- Frame extraction
- FPS/frame count metadata
- Width/height metadata
- Video readability checks
- Basic image processing utilities
```

It is also compatible with Docker when the correct system libraries are installed.

---

## 7. JSONL as the Event Output Format

### Choice

Events are written as JSONL.

### Rationale

JSONL was chosen because it is:

```text
- Stream-friendly
- Easy to validate line-by-line
- Easy to inspect manually
- Easy to ingest into downstream systems
- Suitable for event-based analytics
```

Each line represents one event object.

Verified output:

```text
48 events
0 validation errors
```

---

## 8. Payload JSON Output

### Choice

Alongside JSONL, the pipeline writes a payload JSON file.

### Rationale

Payload JSON is easier for systems or reviewers expecting a single JSON object:

```json
{
  "events": []
}
```

This complements JSONL without replacing it.

---

## 9. Identity Lifecycle Before Event Emission

### Choice

Raw detections are not emitted directly as business events. They are first passed through identity lifecycle, session assignment, event building, and validation.

### Rationale

This avoids treating every raw detection as a customer event. The pipeline enforces:

```text
- Track confirmation
- Session association
- Event construction rules
- Quality validation
```

This is closer to a production event generation flow than simple object detection output.

---

## 10. Camera Role Inference

### Choice

Camera roles are inferred from video filenames and folder context.

Examples:

```text
entry -> ENTRY
zone -> ZONE
billing -> BILLING
```

### Rationale

The hackathon dataset includes video names that contain functional camera hints. Role inference allows the pipeline to process videos without requiring manually authored camera configuration for every run.

### Trade-Off

Role inference is practical for this dataset but not a replacement for calibrated production camera configuration.

---

## 11. Entry-Camera Anchor Fallback

### Choice

When calibrated entry-line crossing is unavailable, confirmed tracks on entry cameras can produce entry events through an explicit fallback.

### Rationale

The provided offline dataset does not include fully calibrated entry-line definitions for every video. Without a fallback, valid entry camera detections may never become customer sessions.

This fallback is marked in metadata and is auditable.

Metadata field:

```text
entry_camera_anchor_fallback
```

### Trade-Off

This is not the same as precise calibrated line crossing. It is a controlled degraded mode for missing calibration.

---

## 12. Cross-Camera Carry-Forward Fallback

### Choice

Cross-camera carry-forward is used to link non-entry camera tracks to active entry-created sessions when calibrated cross-camera ReID is unavailable.

### Rationale

The hackathon CCTV clips are independent per-camera videos. Detector track IDs do not persist globally across separate cameras. Without carry-forward, zone and billing events may be rejected despite valid detections.

Metadata field:

```text
cross_camera_session_carry_forward
```

Verified output:

```text
cross_camera_session_carry_forward=True: 25
cross_camera_session_carry_forward=False: 23
```

### Trade-Off

This is not biometric ReID. It is an auditable fallback for offline multi-camera clips.

---

## 13. Deterministic Fallback for No-Data Paths

### Choice

A deterministic fallback exists for no-data and health-test scenarios.

### Rationale

Health tests and empty data environments still need predictable behavior. The fallback emits schema-valid events and returns explicit mode:

```text
deterministic_fallback
```

### Guardrail

Production video runs should show:

```text
production_yolo
```

not:

```text
deterministic_fallback
```

---

## 14. Full Pytest Suite

### Choice

A broad pytest suite is maintained.

### Rationale

The tests validate application health, event emission, JSONL validation, POS utilities, layout utilities, tracker behavior, video preflight, and fallback behavior.

Verified result:

```text
254 passed
```

---

## 15. Docker with Mounted Data and Models

### Choice

The Docker image should contain source code and dependencies, while `data/` and `models/` should be mounted as volumes.

### Rationale

The video dataset and model weights are large runtime assets. Baking them into the Docker image would make builds slow and unnecessarily large.

Recommended approach:

```text
- Source code copied into image
- requirements.txt installed inside image
- data/ mounted at runtime
- models/ mounted at runtime
```

---

## 16. Why Not External Paid Services

### Choice

The solution avoids external paid APIs or hosted services.

### Rationale

The hackathon solution should be runnable locally or in Docker using the provided dataset and open-source/local dependencies.

Benefits:

```text
- Reproducible local execution
- No API key dependency
- No paid service dependency
- Easier reviewer validation
```

---

## 17. Known Trade-Offs

The following trade-offs are accepted and documented:

```text
- Lightweight YOLO model instead of custom retail-trained model.
- Filename-based camera role inference instead of full manual calibration.
- Entry-camera fallback when calibrated line crossing is unavailable.
- Cross-camera carry-forward fallback instead of biometric ReID.
- No ZONE_DWELL events in latest verified output.
- No BILLING_QUEUE_ABANDON events in latest verified output.
```

These are acceptable for the hackathon scope because output is validated and fallback behavior is explicitly auditable.

---

## 18. Final Choice Summary

```text
Python: fast development and strong CV/API/test ecosystem
FastAPI: clean API and health endpoint layer
SQLAlchemy + SQLite: lightweight local persistence
OpenCV: video reading and metadata preflight
Ultralytics YOLO: local person detection on CCTV frames
JSONL: event-stream friendly output
Pytest: full automated validation
Docker: portable execution with mounted data/model assets
Audited fallbacks: transparent degraded behavior for dataset constraints
```
