"""Production person detector adapters with YOLO/RT-DETR tracking and appearance metadata.

Adds per-person lightweight color histograms so cross-camera ReID/session linking
has appearance evidence instead of relying only on geometry or per-video track IDs.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pipeline.identity.geometry import BoundingBox
from pipeline.tracker import RawDetection

PERSON_CLASS_IDS = {0}


class PersonDetector(Protocol):
    def detect(self, frame: Any) -> tuple[RawDetection, ...]: ...


@dataclass(slots=True)
class DetectorConfig:
    model_path: str | None = None
    backend: str = "auto"
    confidence: float = 0.45
    iou: float = 0.50
    image_size: int = 640
    device: str | None = None
    use_tracking: bool = True
    tracker: str = "bytetrack.yaml"
    color_hist_bins: int = 16


class DisabledPersonDetector:
    def detect(self, frame: Any) -> tuple[RawDetection, ...]:
        return ()


class UltralyticsPersonDetector:
    def __init__(self, config: DetectorConfig) -> None:
        if not config.model_path:
            raise ValueError("Ultralytics detector requires model_path")
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception as exc:
            raise RuntimeError("ultralytics package is not installed") from exc
        self.config = config
        self.model = YOLO(config.model_path)

    def detect(self, frame: Any) -> tuple[RawDetection, ...]:
        kwargs: dict[str, Any] = {
            "conf": self.config.confidence,
            "iou": self.config.iou,
            "imgsz": self.config.image_size,
            "verbose": False,
        }
        if self.config.device:
            kwargs["device"] = self.config.device

        if self.config.use_tracking:
            try:
                results = self.model.track(frame, persist=True, tracker=self.config.tracker, **kwargs)
            except Exception:
                results = self.model.predict(frame, **kwargs)
        else:
            results = self.model.predict(frame, **kwargs)

        detections: list[RawDetection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                cls = int(box.cls[0].item()) if getattr(box, "cls", None) is not None else 0
                if cls not in PERSON_CLASS_IDS:
                    continue
                conf = float(box.conf[0].item()) if getattr(box, "conf", None) is not None else self.config.confidence
                xyxy = [float(v) for v in box.xyxy[0].tolist()]
                bbox = BoundingBox(xyxy[0], xyxy[1], xyxy[2], xyxy[3]).normalized()
                metadata: dict[str, Any] = {
                    "detector_backend": "ultralytics",
                    "model_path": self.config.model_path,
                    "tracking_enabled": self.config.use_tracking,
                    "bbox_width": bbox.width,
                    "bbox_height": bbox.height,
                    "bbox_area": bbox.area,
                }
                try:
                    if getattr(box, "id", None) is not None and box.id is not None:
                        metadata["detector_track_id"] = str(int(box.id[0].item()))
                        metadata["tracker"] = self.config.tracker
                except Exception:
                    pass
                hist = _color_histogram(frame, bbox, bins=self.config.color_hist_bins)
                if hist:
                    metadata["color_histogram"] = hist
                detections.append(RawDetection(bbox=bbox, confidence=conf, class_label="person", metadata=metadata))
        return tuple(detections)


class OpenCVDNNPersonDetector:
    def __init__(self, config: DetectorConfig) -> None:
        if not config.model_path:
            raise ValueError("ONNX detector requires model_path")
        try:
            import cv2  # type: ignore
        except Exception as exc:
            raise RuntimeError("opencv-python package is not installed") from exc
        self.cv2 = cv2
        self.config = config
        self.net = cv2.dnn.readNetFromONNX(str(config.model_path))

    def detect(self, frame: Any) -> tuple[RawDetection, ...]:
        blob = self.cv2.dnn.blobFromImage(frame, 1 / 255.0, (self.config.image_size, self.config.image_size), swapRB=True, crop=False)
        self.net.setInput(blob)
        output = self.net.forward()
        rows = output.reshape(-1, output.shape[-1]) if hasattr(output, "reshape") else []
        h, w = frame.shape[:2]
        detections: list[RawDetection] = []
        for row in rows:
            if len(row) < 6:
                continue
            score = float(row[4])
            class_id = int(row[5])
            if score < self.config.confidence or class_id not in PERSON_CLASS_IDS:
                continue
            x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            if max(x1, y1, x2, y2) <= 1.5:
                x1, x2 = x1 * w, x2 * w
                y1, y2 = y1 * h, y2 * h
            bbox = BoundingBox(x1, y1, x2, y2).normalized()
            metadata = {"detector_backend": "opencv_dnn_onnx", "model_path": self.config.model_path}
            hist = _color_histogram(frame, bbox, bins=self.config.color_hist_bins)
            if hist:
                metadata["color_histogram"] = hist
            detections.append(RawDetection(bbox=bbox, confidence=score, class_label="person", metadata=metadata))
        return tuple(detections)


def create_person_detector(config: DetectorConfig) -> PersonDetector:
    backend = (config.backend or "auto").lower()
    if backend == "disabled" or not config.model_path:
        return DisabledPersonDetector()
    suffix = Path(config.model_path).suffix.lower()
    if backend == "ultralytics" or (backend == "auto" and suffix in {".pt", ".yaml", ".yml"}):
        return UltralyticsPersonDetector(config)
    if backend == "onnx" or (backend == "auto" and suffix == ".onnx"):
        return OpenCVDNNPersonDetector(config)
    return UltralyticsPersonDetector(config)


def _color_histogram(frame: Any, bbox: BoundingBox, *, bins: int = 16) -> list[float]:
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except Exception:
        return []
    try:
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 1, int(bbox.x1)))
        y1 = max(0, min(h - 1, int(bbox.y1)))
        x2 = max(0, min(w, int(bbox.x2)))
        y2 = max(0, min(h, int(bbox.y2)))
        if x2 <= x1 or y2 <= y1:
            return []
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return []
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist_h = cv2.calcHist([hsv], [0], None, [bins], [0, 180]).flatten()
        hist_s = cv2.calcHist([hsv], [1], None, [bins], [0, 256]).flatten()
        hist_v = cv2.calcHist([hsv], [2], None, [bins], [0, 256]).flatten()
        hist = np.concatenate([hist_h, hist_s, hist_v]).astype("float32")
        total = float(hist.sum())
        if total <= 0:
            return []
        hist = hist / total
        return [round(float(v), 6) for v in hist.tolist()]
    except Exception:
        return []
