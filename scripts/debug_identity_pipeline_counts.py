"""Debug production identity pipeline counters per video.

Reports: raw detections -> candidates -> confirmed tracks -> assignments -> built
and quality-approved events. This script is diagnostic only.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from pipeline.identity import ProductionIdentityPipeline
from pipeline.identity.production_identity_pipeline import FrameIdentityInput
from pipeline.identity.types import DetectionSource
from pipeline.layout import infer_store_calibration_from_files
from pipeline.person_detector import DetectorConfig, create_person_detector
from pipeline.tracker import DetectionCandidateFactory

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def discover(data_dir: Path) -> dict[str, list[Path]]:
    stores: dict[str, list[Path]] = {}
    for folder in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        videos = sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS)
        if videos:
            clean = "_".join(part for part in folder.name.upper().replace("-", "_").replace(" ", "_").split("_") if part)
            stores[clean if clean.startswith("STORE_") else f"STORE_{clean}"] = videos
    return stores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--frame-skip", type=int, default=1)
    parser.add_argument("--max-frames-per-video", type=int, default=150)
    parser.add_argument("--entry-only", action="store_true")
    parser.add_argument("--no-tracking", action="store_true")
    args = parser.parse_args()

    import cv2  # type: ignore

    detector = create_person_detector(
        DetectorConfig(
            model_path=args.model_path,
            backend="ultralytics",
            confidence=args.confidence,
            use_tracking=not args.no_tracking,
        )
    )
    factory = DetectionCandidateFactory(min_confidence=0.05)
    report: dict[str, Any] = {
        "tracking_enabled": not args.no_tracking,
        "videos": {},
        "totals": {"raw": 0, "candidates": 0, "confirmed": 0, "assignments": 0, "built": 0, "accepted": 0, "sessions": 0},
    }

    for store_id, videos in discover(Path(args.data_dir)).items():
        calibration = infer_store_calibration_from_files(store_id=store_id, video_files=videos)
        pipe = ProductionIdentityPipeline()
        pipe.register_topology(calibration.topology)
        for video in videos:
            cam_id = next((cid for cid, cam in calibration.cameras.items() if cam.source_file == video.name), None)
            if not cam_id:
                continue
            cam = calibration.require_camera(cam_id)
            if args.entry_only and cam.role.value != "ENTRY":
                continue
            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                report["videos"][str(video)] = {"error": "failed_to_open"}
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or cam.frame_width)
            fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or cam.frame_height)
            counters: dict[str, Any] = {
                "role": cam.role.value,
                "camera_id": cam_id,
                "processed": 0,
                "raw": 0,
                "candidates": 0,
                "confirmed": 0,
                "assignments": 0,
                "built": 0,
                "accepted": 0,
                "diagnostic": 0,
                "rejected_quality": 0,
                "api": 0,
                "detector_track_ids": 0,
            }
            frame_index = 0
            processed = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_index += 1
                if args.frame_skip > 1 and frame_index % args.frame_skip != 0:
                    continue
                processed += 1
                ts = datetime.now(timezone.utc) + timedelta(seconds=frame_index / fps)
                raw = tuple(detector.detect(frame))
                counters["raw"] += len(raw)
                counters["detector_track_ids"] += sum(1 for r in raw if r.metadata.get("detector_track_id") is not None)
                candidates = factory.from_raw(
                    store_id=store_id,
                    camera_id=cam_id,
                    frame_index=frame_index,
                    timestamp=ts,
                    detections=raw,
                    source=DetectionSource.PERSON_DETECTOR,
                    source_file=video.name,
                )
                counters["candidates"] += len(candidates)
                result = pipe.process_frame(
                    FrameIdentityInput(
                        store_id=store_id,
                        camera_id=cam_id,
                        frame_index=frame_index,
                        timestamp=ts,
                        detections=candidates,
                        frame_width=fw,
                        frame_height=fh,
                        entry_lines=cam.entry_lines,
                        exit_lines=cam.exit_lines,
                        zones=cam.zones,
                        queue_depth=max(1, len(candidates)) if cam.role.value == "BILLING" and candidates else None,
                    )
                )
                counters["confirmed"] += len(result.track_update.confirmed_tracks)
                counters["assignments"] += len(result.assignments)
                counters["built"] += len(result.built_events)
                counters["accepted"] += result.quality_result.accepted_count
                counters["diagnostic"] += result.quality_result.diagnostic_count
                counters["rejected_quality"] += result.quality_result.rejected_count
                counters["api"] += len(result.api_events)
                if processed >= args.max_frames_per_video:
                    break
            cap.release()
            counters["processed"] = processed
            counters["sessions_after_video"] = pipe.snapshot().total_session_count
            report["videos"][str(video)] = counters
            for key in ["raw", "candidates", "confirmed", "assignments", "built", "accepted"]:
                report["totals"][key] += int(counters[key])
            report["totals"]["sessions"] = pipe.snapshot().total_session_count
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
