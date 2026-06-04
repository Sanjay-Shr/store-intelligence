"""Video preflight and metadata report helpers for Store Intelligence.

This module is intentionally dependency-tolerant:
- If OpenCV is available, video metadata is read from real files.
- If OpenCV is unavailable or a file cannot be opened, the report remains
  schema-stable and records a warning instead of crashing.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


@dataclass(slots=True)
class VideoInfo:
    path: str
    readable: bool
    frame_count: int = 0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    duration_seconds: float = 0.0
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        # slots=True dataclasses do not have __dict__, so use asdict().
        return asdict(self)


@dataclass(slots=True)
class VideoPreflightReport:
    success: bool
    video_count: int
    readable_video_count: int
    warnings: list[str] = field(default_factory=list)
    videos: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "video_count": self.video_count,
            "readable_video_count": self.readable_video_count,
            "warnings": list(self.warnings),
            "videos": list(self.videos),
        }


def discover_videos(data_dir: str | Path = "data") -> list[Path]:
    root = Path(data_dir)
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in VIDEO_EXTENSIONS)


def preflight_videos(data_dir: str | Path = "data") -> VideoPreflightReport:
    infos: list[dict[str, Any]] = []
    warnings: list[str] = []

    for video_path in discover_videos(data_dir):
        info = _read_video_info(video_path)
        if not info.readable:
            warnings.append(f"{info.path}: {info.warning or 'not readable'}")
        infos.append(info.to_dict())

    readable_count = sum(1 for item in infos if item.get("readable") is True)
    return VideoPreflightReport(
        success=bool(infos) and readable_count == len(infos),
        video_count=len(infos),
        readable_video_count=readable_count,
        warnings=warnings,
        videos=infos,
    )


def summarize_video_metadata(videos: Iterable[dict[str, Any]]) -> dict[str, Any]:
    items = list(videos or [])
    return {
        "video_count": len(items),
        "readable_count": sum(1 for item in items if item.get("readable") is True),
        "total_duration_seconds": sum(float(item.get("duration_seconds") or 0.0) for item in items),
    }


def write_video_preflight_report(report: VideoPreflightReport | dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def _read_video_info(path: Path) -> VideoInfo:
    try:
        import cv2  # type: ignore
    except Exception as exc:
        return VideoInfo(path=str(path), readable=False, warning=f"opencv_unavailable: {exc}")

    cap = None
    try:
        cap = cv2.VideoCapture(str(path))
        readable = bool(cap.isOpened())
        if not readable:
            return VideoInfo(path=str(path), readable=False, warning="failed_to_open")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = float(frame_count / fps) if fps > 0 else 0.0

        return VideoInfo(
            path=str(path),
            readable=True,
            frame_count=frame_count,
            fps=fps,
            width=width,
            height=height,
            duration_seconds=duration,
            warning=None,
        )
    except Exception as exc:
        return VideoInfo(path=str(path), readable=False, warning=str(exc))
    finally:
        if cap is not None:
            cap.release()


__all__ = [
    "VIDEO_EXTENSIONS",
    "VideoInfo",
    "VideoPreflightReport",
    "discover_videos",
    "preflight_videos",
    "summarize_video_metadata",
    "write_video_preflight_report",
]
