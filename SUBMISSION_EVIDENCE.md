# Store Intelligence Submission Evidence

## Test Results

- Health pipeline tests: 29 passed
- Full pytest suite: 254 passed

## Production YOLO Run

Command output generated:

- `data/output/events_production_yolo_final_after_detect_env_fix.jsonl`
- `data/output/events_production_yolo_final_after_detect_env_fix_payload.json`

Validation:

- 48 events
- 0 validation errors

Event type coverage:

- ENTRY: 23
- ZONE_ENTER: 15
- BILLING_QUEUE_JOIN: 9
- ZONE_EXIT: 1

Fallback audit metadata:

- cross_camera_session_carry_forward=True: 25
- cross_camera_session_carry_forward=False: 23

## Notes

The pipeline uses YOLOv8n through Ultralytics for real person detection. Because the provided CCTV files are independent per-camera videos and calibrated cross-camera identity is unavailable, the system uses auditable fallback metadata for cross-camera session carry-forward. The solution does not claim biometric ReID.