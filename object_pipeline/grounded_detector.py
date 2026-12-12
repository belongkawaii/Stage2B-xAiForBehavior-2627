"""Local Grounding DINO RGB proposals with explicit caption-token assignment.

Unlike phrase-string postprocessing, each query is assigned to one canonical
Object label using only the semantic tokens inside that label's caption span.
Articles, periods and special tokens never contribute to the class score.
Only measured detector boxes are returned; no pose or Relation is inferred.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import PackageNotFoundError, version
import math
from pathlib import Path
import sys

from .detector import class_nms, tile_boxes


QUERIES = (
    ("person", "a person"),
    ("bottle", "a water bottle"),
    ("cup", "a cup"),
    ("cell phone", "a smartphone"),
    ("laptop", "a laptop"),
    ("mouse", "a computer mouse"),
    ("pen", "a pen"),
    ("book", "a book"),
    ("notebook", "a notebook"),
)


def build_caption(queries=QUERIES):
    """Build one caption and semantic character spans, excluding leading 'a '."""
    caption, spans = "", {}
    for label, phrase in queries:
        if caption:
            caption += " "
        start = len(caption)
        caption += phrase + "."
        semantic_start = start + (2 if phrase.startswith("a ") else 0)
        spans[label] = (semantic_start, start + len(phrase))
    return caption, spans


def caption_token_masks(offsets, spans):
    """Map lexical tokens to labels using character offsets, never decoded text."""
    masks = {}
    for label, (start, end) in spans.items():
        indices = [index for index, (left, right) in enumerate(offsets)
                   if right > left and left < end and right > start]
        if not indices:
            raise ValueError(f"Tokenizer returned no semantic tokens for grounding label {label!r}.")
        masks[label] = indices
    return masks


def normalised_box_to_pixels(box, width, height):
    """Convert normalized cxcywh to clipped xyxy in the current RGB view."""
    if len(box) != 4 or not all(math.isfinite(value) for value in box):
        return None
    cx, cy, box_width, box_height = box
    if box_width <= 0 or box_height <= 0:
        return None
    result = [
        max(0.0, float((cx - box_width / 2) * width)),
        max(0.0, float((cy - box_height / 2) * height)),
        min(float(width), float((cx + box_width / 2) * width)),
        min(float(height), float((cy + box_height / 2) * height)),
    ]
    return result if result[0] < result[2] and result[1] < result[3] else None


def decode_token_predictions(token_probabilities, normalised_boxes, masks,
                             width, height, threshold, queries=QUERIES):
    """Assign each decoder query by its best semantic-token label score."""
    if len(token_probabilities) != len(normalised_boxes):
        raise ValueError("Grounding DINO returned inconsistent query and box counts.")
    labels = list(masks)
    phrases = dict(queries)
    max_index = max(index for indices in masks.values() for index in indices)
    detections = []
    for token_scores, box in zip(token_probabilities, normalised_boxes):
        if len(token_scores) <= max_index:
            raise ValueError("Grounding DINO logits do not cover the caption's semantic token indices.")
        scores = [max(token_scores[index] for index in masks[label]) for label in labels]
        best = max(range(len(scores)), key=lambda index: scores[index])
        score = float(scores[best])
        if not math.isfinite(score) or not threshold <= score <= 1:
            continue
        xyxy = normalised_box_to_pixels(box, width, height)
        if xyxy is not None:
            label = labels[best]
            detections.append({"bbox": xyxy, "detector_label": label,
                               "detector_score": score, "grounding_prompt": phrases[label]})
    return detections


def _tensor_list(value):
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return value.tolist() if hasattr(value, "tolist") else list(value)


class GroundedDetector:
    """Load a local Grounding DINO snapshot and produce canonical RGB boxes."""

    def __init__(self, model_path: Path, deps_path: Path | None = None,
                 threshold=0.2, nms_iou=0.4, tile_size=0, *, imgsz=640, device="cpu"):
        self.model_path = Path(model_path).expanduser().resolve()
        self.deps_path = Path(deps_path).expanduser().resolve() if deps_path else None
        if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("Grounded detection threshold must be finite and in (0, 1].")
        if not isinstance(nms_iou, (int, float)) or not math.isfinite(nms_iou) or not 0 < nms_iou <= 1:
            raise ValueError("Grounded NMS IoU must be finite and in (0, 1].")
        if not isinstance(tile_size, int) or isinstance(tile_size, bool) or tile_size < 0:
            raise ValueError("Grounded tile size must be a nonnegative integer.")
        if not isinstance(imgsz, int) or isinstance(imgsz, bool) or imgsz < 32:
            raise ValueError("Grounded image size must be an integer of at least 32.")
        self.threshold, self.nms_iou = float(threshold), float(nms_iou)
        self.tile_size, self.imgsz, self.device = tile_size, imgsz, str(device)
        self.caption, self.spans = build_caption()
        self._model = self._processor = self._torch = None
        self._masks = None
        self._hashes = None

    def _check_local_model(self):
        required = ("config.json", "preprocessor_config.json", "tokenizer.json", "model.safetensors")
        if not self.model_path.is_dir():
            raise FileNotFoundError(f"Local Grounding DINO snapshot not found: {self.model_path}")
        missing = [name for name in required if not (self.model_path / name).is_file()]
        if missing:
            raise FileNotFoundError(
                "Local Grounding DINO snapshot is incomplete: " + ", ".join(missing)
                + ". Use the explicit model setup step; inference never downloads files."
            )

    def metadata(self):
        self._check_local_model()
        if self._hashes is None:
            self._hashes = {}
            for name in ("config.json", "preprocessor_config.json", "tokenizer.json", "model.safetensors"):
                digest = hashlib.sha256()
                with (self.model_path / name).open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                self._hashes[name] = digest.hexdigest()
        try:
            transformers_version = version("transformers")
        except PackageNotFoundError:
            transformers_version = None
        return {
            "backend": "Grounding DINO local text-grounded RGB detection",
            "model_path": str(self.model_path), "model_files_sha256": dict(self._hashes),
            "package_version": transformers_version,
            "supported_detector_labels": [label for label, _ in QUERIES],
            "label_count": len(QUERIES), "grounding_caption": self.caption,
            "grounding_queries": dict(QUERIES),
            "semantic_token_indices": self._masks,
            "class_assignment": "max sigmoid probability over label semantic tokens; one best label per query",
            "excluded_scoring_tokens": "articles, periods and tokenizer special tokens",
            "detection_threshold": self.threshold, "class_nms_iou": self.nms_iou,
            "imgsz": self.imgsz, "longest_edge": round(self.imgsz * 1333 / 800),
            "device": self.device, "tile_size": self.tile_size, "tile_overlap_fraction": 0.2,
            "bbox_format": "xyxy", "coordinate_space": "original_image_pixels",
            "person_filter": "caller", "local_files_only": True,
        }

    def __enter__(self):
        self._check_local_model()
        if self._model is not None:
            raise RuntimeError("Grounded detector context is already open.")
        if self.deps_path is not None and self.deps_path.is_dir() and str(self.deps_path) not in sys.path:
            sys.path.insert(0, str(self.deps_path))
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except (ImportError, OSError) as error:
            raise RuntimeError("Grounding DINO requires transformers, torch and compatible torchvision dependencies.") from error
        processor = AutoProcessor.from_pretrained(str(self.model_path), local_files_only=True)
        try:
            offsets = processor.tokenizer(self.caption, return_offsets_mapping=True)["offset_mapping"]
        except (NotImplementedError, KeyError) as error:
            raise RuntimeError("Grounding DINO needs its local fast tokenizer with character-offset support.") from error
        masks = caption_token_masks(_tensor_list(offsets), self.spans)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(str(self.model_path), local_files_only=True)
        model.to(self.device)
        model.eval()
        self._model, self._processor, self._torch, self._masks = model, processor, torch, masks
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._model = self._processor = self._torch = None

    def detect(self, image):
        if self._model is None:
            raise RuntimeError("Open GroundedDetector with a 'with' statement before detection.")
        image = image.convert("RGB")
        width, height = image.size
        if width < 1 or height < 1:
            raise ValueError("Cannot detect objects in an empty image.")
        views = [(0, 0, width, height), *tile_boxes(width, height, self.tile_size)]
        detections = []
        for view_index, (left, top, right, bottom) in enumerate(views):
            view = image.crop((left, top, right, bottom))
            inputs = self._processor(
                images=view, text=self.caption, return_tensors="pt",
                size={"shortest_edge": self.imgsz, "longest_edge": round(self.imgsz * 1333 / 800)},
            )
            inputs = {key: value.to(self.device) if hasattr(value, "to") else value for key, value in inputs.items()}
            with self._torch.inference_mode():
                output = self._model(**inputs)
            proposals = decode_token_predictions(
                _tensor_list(output.logits.sigmoid()[0]), _tensor_list(output.pred_boxes[0]),
                self._masks, right - left, bottom - top, self.threshold,
            )
            for proposal in proposals:
                x1, y1, x2, y2 = proposal["bbox"]
                if ((left > 0 and x1 <= 1) or (top > 0 and y1 <= 1)
                    or (right < width and x2 >= right - left - 1)
                    or (bottom < height and y2 >= bottom - top - 1)):
                    continue
                detections.append({**proposal, "bbox": [x1 + left, y1 + top, x2 + left, y2 + top],
                                   "detector_view": "full" if view_index == 0 else "tile"})
        return class_nms(detections, self.nms_iou)
