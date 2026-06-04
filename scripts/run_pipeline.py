from __future__ import annotations
import argparse, json
from pipeline.detect import run_detection_pipeline
from pipeline.emit import validate_jsonl_file

def main() -> None:
    parser = argparse.ArgumentParser(description="Run production Store Intelligence pipeline")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="data/output/events_production.jsonl")
    parser.add_argument("--payload-output", default="data/output/events_production_payload.json")
    parser.add_argument("--frame-skip", type=int, default=5)
    parser.add_argument("--max-frames-per-video", type=int, default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--detector-backend", default="auto", choices=["auto", "ultralytics", "onnx", "disabled"])
    parser.add_argument("--detector-confidence", type=float, default=0.45)
    parser.add_argument("--detector-device", default=None)
    parser.add_argument("--no-motion-fallback", action="store_true")
    args = parser.parse_args()
    summary = run_detection_pipeline(
        data_dir=args.data_dir,
        output=args.output,
        payload_output=args.payload_output,
        frame_skip=max(1, args.frame_skip),
        max_frames_per_video=args.max_frames_per_video,
        model_path=args.model_path,
        detector_backend=args.detector_backend,
        detector_confidence=args.detector_confidence,
        detector_device=args.detector_device,
        no_motion_fallback=args.no_motion_fallback,
    )
    count, errors = validate_jsonl_file(args.output)
    summary["validation"] = {"count": count, "errors": errors[:50]}
    print(json.dumps(summary, indent=2))
    if errors:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
