"""RGB object detection with existing local EfficientDet-Lite2 assets.

Provenance: adapts the image-space box restoration and NMS approach from
LLM_Relation_Unified/bodypart/run_bodypart.py. Pose and relation inference are
deliberately absent. Detector labels remain separate from Object concepts.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys
import zipfile


def box_iou(first, second):
    """Return intersection over union for xyxy boxes without third-party code."""
    overlap = max(0.0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0.0, min(first[3], second[3]) - max(first[1], second[1])
    )
    area_a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_a + area_b - overlap
    return overlap / union if union > 0 else 0.0


def class_nms(detections, threshold):
    """Suppress overlapping boxes only when the detector classes agree."""
    selected = []
    for detection in sorted(detections, key=lambda item: -item["detector_score"]):
        if all(
            detection["detector_label"] != kept["detector_label"]
            or box_iou(detection["bbox"], kept["bbox"]) < threshold
            for kept in selected
        ):
            selected.append(detection)
    return selected


def _axis_starts(length, size):
    if length <= size:
        return [0]
    step = max(1, int(size * 0.8))
    starts = list(range(0, length - size + 1, step))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def tile_boxes(width, height, tile_size):
    """Yield square sliding views, including the far image edges (20% overlap)."""
    if tile_size <= 0 or (width <= tile_size and height <= tile_size):
        return []
    return [
        (left, top, min(width, left + tile_size), min(height, top + tile_size))
        for top in _axis_starts(height, tile_size)
        for left in _axis_starts(width, tile_size)
    ]


class EfficientDetDetector:
    """Context-managed MediaPipe detector; all returned boxes use original pixels."""

    def __init__(self, model_path: Path, deps_path: Path | None = None,
                 threshold=0.18, nms_iou=0.4, tile_size: int = 0):
        self.model_path = Path(model_path).expanduser().resolve()
        self.deps_path = Path(deps_path).expanduser().resolve() if deps_path else None
        if not (math.isfinite(threshold) and 0 < threshold <= 1):
            raise ValueError("Detection threshold must be finite and in (0, 1].")
        if not (math.isfinite(nms_iou) and 0 < nms_iou <= 1):
            raise ValueError("NMS IoU must be finite and in (0, 1].")
        if not isinstance(tile_size, int) or isinstance(tile_size, bool) or tile_size < 0:
            raise ValueError("Tile size must be a nonnegative integer.")
        self.threshold = float(threshold)
        self.nms_iou = float(nms_iou)
        self.tile_size = tile_size
        self._model = self._mp = self._np = None

    def _labels(self):
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Local EfficientDet model not found: {self.model_path}")
        try:
            with zipfile.ZipFile(self.model_path) as archive:
                names = [name for name in archive.namelist() if Path(name).name == "labels.txt"]
                if not names:
                    raise ValueError("No labels.txt metadata in the local detector model.")
                labels = archive.read(names[0]).decode("utf-8-sig").splitlines()
        except zipfile.BadZipFile as error:
            raise ValueError("Detector model must contain its labels.txt metadata.") from error
        return [label.strip() for label in labels if label.strip() and label.strip() != "???"]

    def metadata(self):
        labels = self._labels()
        return {
            "backend": "MediaPipe EfficientDet-Lite2",
            "model_path": str(self.model_path),
            "model_sha256": hashlib.sha256(self.model_path.read_bytes()).hexdigest(),
            "supported_detector_labels": labels,
            "label_count": len(labels),
            "detection_threshold": self.threshold,
            "class_nms_iou": self.nms_iou,
            "tile_size": self.tile_size,
            "tile_overlap_fraction": 0.2,
            "bbox_format": "xyxy",
            "coordinate_space": "original_image_pixels",
            "person_filter": "caller",
        }

    def __enter__(self):
        self._labels()
        if self._model is not None:
            raise RuntimeError("Detector context is already open.")
        if self.deps_path is not None:
            if not (self.deps_path / "mediapipe" / "__init__.py").is_file():
                raise RuntimeError(f"MediaPipe dependency directory is missing: {self.deps_path}")
            if str(self.deps_path) not in sys.path:
                sys.path.insert(0, str(self.deps_path))
        try:
            import mediapipe as mp
            import numpy as np
            from mediapipe.tasks.python import vision
        except (ImportError, OSError) as error:
            raise RuntimeError(
                "MediaPipe and NumPy are required. Use the existing local BodyPart .deps "
                "directory with --mediapipe-deps or install the documented dependencies."
            ) from error
        options = vision.ObjectDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.IMAGE,
            score_threshold=self.threshold,
        )
        self._model = vision.ObjectDetector.create_from_options(options)
        self._mp, self._np = mp, np
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self._model is not None:
            self._model.close()
        self._model = self._mp = self._np = None

    def detect(self, image):
        if self._model is None:
            raise RuntimeError("Open EfficientDetDetector with a 'with' statement before detection.")
        image = image.convert("RGB")
        width, height = image.size
        if width < 1 or height < 1:
            raise ValueError("Cannot detect objects in an empty image.")
        views = [(0, 0, width, height), *tile_boxes(width, height, self.tile_size)]
        detections = []
        for left, top, right, bottom in views:
            view = image.crop((left, top, right, bottom))
            pixels = self._np.ascontiguousarray(self._np.asarray(view))
            frame = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=pixels)
            for detected in self._model.detect(frame).detections:
                if not detected.categories:
                    continue
                category = max(detected.categories, key=lambda item: item.score)
                label = (category.category_name or category.display_name or "").strip()
                score = float(category.score)
                if not label or label == "???" or not math.isfinite(score) or score < self.threshold:
                    continue
                box = detected.bounding_box
                values = (box.origin_x, box.origin_y, box.width, box.height)
                if not all(math.isfinite(value) for value in values):
                    continue
                x1 = max(0.0, float(box.origin_x))
                y1 = max(0.0, float(box.origin_y))
                x2 = min(float(right - left), float(box.origin_x + box.width))
                y2 = min(float(bottom - top), float(box.origin_y + box.height))
                if x2 <= x1 or y2 <= y1:
                    continue
                # A tile edge can cut one object into several apparently distinct
                # boxes. Keep boxes touching the actual image edge, but reject
                # detections visibly truncated by an artificial view boundary.
                if ((left > 0 and x1 <= 1)
                    or (top > 0 and y1 <= 1)
                    or (right < width and x2 >= right - left - 1)
                    or (bottom < height and y2 >= bottom - top - 1)):
                    continue
                detections.append({
                    "bbox": [x1 + left, y1 + top, x2 + left, y2 + top],
                    "detector_label": label,
                    "detector_score": score,
                })
        return class_nms(detections, self.nms_iou)
