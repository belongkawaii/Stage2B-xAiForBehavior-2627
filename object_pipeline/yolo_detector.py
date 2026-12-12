"""Local Ultralytics RGB detector implementing the existing detector contract.

This optional backend complements EfficientDet for small, partially occluded
objects. It loads an existing detection checkpoint only; installation and model
downloads belong to the explicit setup step. Geometry follows detector.py:
measure each full/tiled RGB view, restore original pixels, then class-wise NMS.
No pose, Relation inference, or predicted tracking box enters this module.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version
import math
from pathlib import Path
import sys

from .detector import class_nms, tile_boxes


def _as_list(values):
    """Accept Torch/NumPy outputs while keeping model-free tests lightweight."""
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    return values.tolist() if hasattr(values, "tolist") else list(values)


def _label(name):
    return " ".join(str(name).strip().casefold().replace("_", " ").split())


class YoloDetector:
    """Context-managed local YOLO detection with optional overlapping RGB views."""

    def __init__(self, model_path: Path, deps_path: Path | None = None,
                 threshold=0.12, nms_iou=0.4, tile_size=0, *, imgsz=960, device="cpu"):
        self.model_path = Path(model_path).expanduser().resolve()
        self.deps_path = Path(deps_path).expanduser().resolve() if deps_path else None
        if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("YOLO detection threshold must be finite and in (0, 1].")
        if not isinstance(nms_iou, (int, float)) or not math.isfinite(nms_iou) or not 0 < nms_iou <= 1:
            raise ValueError("YOLO NMS IoU must be finite and in (0, 1].")
        if not isinstance(tile_size, int) or isinstance(tile_size, bool) or tile_size < 0:
            raise ValueError("YOLO tile size must be a nonnegative integer.")
        if not isinstance(imgsz, int) or isinstance(imgsz, bool) or imgsz < 32:
            raise ValueError("YOLO inference image size must be an integer of at least 32.")
        self.threshold, self.nms_iou = float(threshold), float(nms_iou)
        device_name = str(device).strip().casefold()
        self.tile_size, self.imgsz = tile_size, imgsz
        self.device = "0" if device_name == "cuda" else device_name
        self._model = None
        self._package_version = None

    def _check_local_model(self):
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Local YOLO checkpoint not found: {self.model_path}. "
                "Run the explicit model setup step; inference never downloads a checkpoint."
            )
        if self.model_path.suffix.casefold() != ".pt" or self.model_path.stat().st_size == 0:
            raise ValueError("YOLO backend requires a nonempty local detection .pt checkpoint.")

    def _names(self):
        names = getattr(self._model, "names", {}) if self._model is not None else {}
        if isinstance(names, dict):
            return {int(identifier): _label(name) for identifier, name in names.items()}
        if isinstance(names, (list, tuple)):
            return {identifier: _label(name) for identifier, name in enumerate(names)}
        raise ValueError("The YOLO model must provide a class-name dictionary or list.")

    def metadata(self):
        self._check_local_model()
        names = self._names()
        return {
            "backend": "Ultralytics YOLO local detection",
            "model_path": str(self.model_path),
            "model_sha256": hashlib.sha256(self.model_path.read_bytes()).hexdigest(),
            "package_version": self._package_version,
            "supported_detector_labels": [names[index] for index in sorted(names)],
            "label_count": len(names),
            "labels_source": "loaded_checkpoint_names" if self._model is not None else "available_after_context_open",
            "detection_threshold": self.threshold,
            "class_nms_iou": self.nms_iou,
            "imgsz": self.imgsz,
            "device": self.device,
            "tile_size": self.tile_size,
            "tile_overlap_fraction": 0.2,
            "bbox_format": "xyxy",
            "coordinate_space": "original_image_pixels",
            "person_filter": "caller",
            "checkpoint_download_policy": "explicit_setup_only",
        }

    def __enter__(self):
        self._check_local_model()
        if self._model is not None:
            raise RuntimeError("YOLO detector context is already open.")
        if self.deps_path is not None:
            if not (self.deps_path / "ultralytics" / "__init__.py").is_file():
                raise RuntimeError(f"Ultralytics dependency directory is missing: {self.deps_path}")
            if str(self.deps_path) not in sys.path:
                sys.path.insert(0, str(self.deps_path))
        try:
            import ultralytics
        except (ImportError, OSError) as error:
            raise RuntimeError(
                "YOLO detection requires ultralytics and a compatible torch/torchvision pair. "
                "Install the documented optional detector dependencies before inference."
            ) from error
        # Resolve/check the full local filename before passing it to YOLO so a
        # missing filename cannot trigger Ultralytics' weight auto-download.
        self._model = ultralytics.YOLO(str(self.model_path), task="detect")
        try:
            self._package_version = version("ultralytics")
        except PackageNotFoundError:
            self._package_version = getattr(ultralytics, "__version__", None)
        if not self._names():
            self._model = None
            raise ValueError("The YOLO checkpoint does not provide detection class names.")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._model = None

    def detect(self, image):
        if self._model is None:
            raise RuntimeError("Open YoloDetector with a 'with' statement before detection.")
        image = image.convert("RGB")
        width, height = image.size
        if width < 1 or height < 1:
            raise ValueError("Cannot detect objects in an empty image.")
        views = [(0, 0, width, height), *tile_boxes(width, height, self.tile_size)]
        detections = []
        for view_index, (left, top, right, bottom) in enumerate(views):
            view = image.crop((left, top, right, bottom))
            results = self._model.predict(
                source=view, imgsz=self.imgsz, conf=self.threshold,
                iou=self.nms_iou, device=self.device, verbose=False, save=False,
            )
            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue
                names = getattr(result, "names", None) or self._names()
                rows, scores, classes = (_as_list(boxes.xyxy), _as_list(boxes.conf), _as_list(boxes.cls))
                if not len(rows) == len(scores) == len(classes):
                    raise ValueError("YOLO returned inconsistent box, score and class arrays.")
                for box, raw_score, raw_class in zip(rows, scores, classes):
                    if len(box) != 4 or not all(math.isfinite(value) for value in [*box, raw_score, raw_class]):
                        continue
                    score, class_id = float(raw_score), int(raw_class)
                    if score < self.threshold or not 0 <= score <= 1 or raw_class != class_id:
                        continue
                    try:
                        label = _label(names[class_id])
                    except (KeyError, IndexError):
                        continue
                    if not label or label == "???":
                        continue
                    x1, y1 = max(0.0, float(box[0])), max(0.0, float(box[1]))
                    x2, y2 = min(float(right - left), float(box[2])), min(float(bottom - top), float(box[3]))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    if ((left > 0 and x1 <= 1)
                        or (top > 0 and y1 <= 1)
                        or (right < width and x2 >= right - left - 1)
                        or (bottom < height and y2 >= bottom - top - 1)):
                        continue
                    detections.append({
                        "bbox": [x1 + left, y1 + top, x2 + left, y2 + top],
                        "detector_label": label, "detector_score": score,
                        "detector_view": "full" if view_index == 0 else "tile",
                    })
        return class_nms(detections, self.nms_iou)
