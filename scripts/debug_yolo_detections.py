"""Debug YOLO/RT-DETR person detections on Store Intelligence videos.

Purpose:
- Verify whether the model is actually detecting people in the provided videos.
- Report per-video processed frame count, person detection count, confidence range.
- Optionally save annotated sample frames for visual inspection.

This script does NOT generate business events. It only diagnoses detector output.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def iter_videos(data_dir: Path):
    for p in sorted(data_dir.rglob("*")):
        if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
            yield p


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug YOLO/RT-DETR person detections on videos")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--frame-skip", type=int, default=10)
    parser.add_argument("--max-frames-per-video", type=int, default=50)
    parser.add_argument("--save-samples", action="store_true")
    parser.add_argument("--samples-dir", default="data/output/detector_samples")
    args = parser.parse_args()

    import cv2  # type: ignore
    from ultralytics import YOLO  # type: ignore

    data_dir = Path(args.data_dir)
    model = YOLO(args.model_path)
    samples_dir = Path(args.samples_dir)
    if args.save_samples:
        samples_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "model_path": args.model_path,
        "confidence": args.confidence,
        "frame_skip": args.frame_skip,
        "max_frames_per_video": args.max_frames_per_video,
        "videos": {},
        "totals": {
            "videos": 0,
            "processed_frames": 0,
            "frames_with_person": 0,
            "person_detections": 0,
        },
    }

    for video in iter_videos(data_dir):
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            report["videos"][str(video)] = {"error": "failed_to_open"}
            continue

        processed = 0
        frames_with_person = 0
        person_detections = 0
        confidence_values: list[float] = []
        sample_saved = False
        frame_index = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            if args.frame_skip > 1 and frame_index % args.frame_skip != 0:
                continue
            processed += 1
            results = model.predict(frame, conf=args.confidence, verbose=False)
            frame_persons = []
            for result in results:
                boxes = getattr(result, "boxes", None)
                if boxes is None:
                    continue
                for box in boxes:
                    cls = int(box.cls[0].item()) if getattr(box, "cls", None) is not None else -1
                    if cls != 0:
                        continue
                    conf = float(box.conf[0].item()) if getattr(box, "conf", None) is not None else 0.0
                    xyxy = [float(x) for x in box.xyxy[0].tolist()]
                    frame_persons.append({"confidence": conf, "bbox": xyxy})
                    confidence_values.append(conf)

            if frame_persons:
                frames_with_person += 1
                person_detections += len(frame_persons)
                if args.save_samples and not sample_saved:
                    annotated = frame.copy()
                    for det in frame_persons:
                        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(annotated, f"person {det['confidence']:.2f}", (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    safe_name = "_".join(video.with_suffix("").parts[-3:]).replace(" ", "_").replace("-", "_")
                    cv2.imwrite(str(samples_dir / f"{safe_name}_frame_{frame_index}.jpg"), annotated)
                    sample_saved = True

            if processed >= args.max_frames_per_video:
                break

        cap.release()
        item = {
            "processed_frames": processed,
            "frames_with_person": frames_with_person,
            "person_detections": person_detections,
            "min_confidence": min(confidence_values) if confidence_values else None,
            "max_confidence": max(confidence_values) if confidence_values else None,
            "avg_confidence": (sum(confidence_values) / len(confidence_values)) if confidence_values else None,
        }
        report["videos"][str(video)] = item
        report["totals"]["videos"] += 1
        report["totals"]["processed_frames"] += processed
        report["totals"]["frames_with_person"] += frames_with_person
        report["totals"]["person_detections"] += person_detections

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
