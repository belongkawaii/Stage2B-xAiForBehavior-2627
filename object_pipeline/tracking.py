"""Track detected object instances without pose or relation inference.

The motion/IoU association idea comes from Unified's BottleTracker.  This
implementation adds class and appearance gates, global one-to-one assignment,
source-frame ageing, deterministic IDs, and explicit missing observations.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from math import hypot, isfinite, sqrt
from numbers import Integral, Real
from typing import Any


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def _unit(values: Any) -> list[float]:
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("appearance must be a nonempty numeric embedding.")
    vector = [_number(value, "appearance") for value in values]
    norm = sqrt(sum(value * value for value in vector))
    if not isfinite(norm) or norm <= 1e-12:
        raise ValueError("appearance must have a finite nonzero norm.")
    return [value / norm for value in vector]


def _center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _association_label(detection: dict[str, Any]) -> str:
    """Use caller-accepted object identity while retaining the detector label.

    This helper does not decide or correct a class. Acceptance and any visual
    relabeling must already have happened upstream of the tracker.
    """
    return detection.get("association_label") or detection.get("accepted_concept_id") or detection["detector_label"]


def _iou(a: list[float], b: list[float]) -> float:
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


@dataclass
class _Track:
    track_id: str
    detection: dict[str, Any]
    first_seen: int
    last_seen: int
    appearance: list[float] | None
    velocity: tuple[float, float] = (0.0, 0.0)
    observed_count: int = 1
    gaps: list[dict[str, int]] = field(default_factory=list)
    pending_gap: dict[str, int] | None = None


class ObjectTracker:
    """Associate measurements; IDs are local to one tracker/video instance.

    ``image_size`` is ``(width, height)`` and input ``bbox`` is original-image
    pixel ``[x1, y1, x2, y2]``. ``max_age`` counts source-frame intervals, even
    when updates sample a sparse sequence. A track last observed at frame 10
    with max_age=3 can match frame 13, but has expired before frame 14.

    Predicted boxes are used only for association. A lost observation always
    has ``bbox=None``; no prediction is exported as a measured location.
    """

    def __init__(
        self,
        max_age: int = 3,
        min_iou: float = 0.1,
        max_center_distance: float = 1.0,
        max_appearance_distance: float = 0.4,
    ) -> None:
        if isinstance(max_age, bool) or not isinstance(max_age, Integral) or max_age < 1:
            raise ValueError("max_age must be a positive integer in source-frame intervals.")
        self.max_age = int(max_age)
        self.min_iou = _number(min_iou, "min_iou")
        self.max_center_distance = _number(max_center_distance, "max_center_distance")
        self.max_appearance_distance = _number(max_appearance_distance, "max_appearance_distance")
        if not 0 <= self.min_iou <= 1:
            raise ValueError("min_iou must be in [0, 1].")
        if self.max_center_distance < 0:
            raise ValueError("max_center_distance must be nonnegative.")
        if not 0 <= self.max_appearance_distance <= 2:
            raise ValueError("max_appearance_distance must be in [0, 2].")
        self._tracks: dict[str, _Track] = {}
        self._summaries: list[dict[str, Any]] = []
        self._next_id = 1
        self._last_frame: int | None = None
        self._image_size: tuple[int, int] | None = None
        self._appearance_dim: int | None = None
        self._closed = False

    def _validate(
        self, detections: Any, frame_index: Any, image_size: Any
    ) -> tuple[list[dict[str, Any]], tuple[int, int], int | None]:
        if self._closed:
            raise ValueError("This tracker is finalized; create a new tracker for another video.")
        if isinstance(frame_index, bool) or not isinstance(frame_index, Integral) or frame_index < 0:
            raise ValueError("frame_index must be a nonnegative source-frame integer.")
        if self._last_frame is not None and frame_index <= self._last_frame:
            raise ValueError("frame_index must be strictly increasing.")
        if not isinstance(image_size, (tuple, list)) or len(image_size) != 2 or any(
            isinstance(value, bool) or not isinstance(value, Integral) or value <= 0
            for value in image_size
        ):
            raise ValueError("image_size must contain positive integer (width, height).")
        size = tuple(int(value) for value in image_size)
        if self._image_size is not None and size != self._image_size:
            raise ValueError("image_size changed; track one stable source coordinate system.")
        if not isinstance(detections, list):
            raise ValueError("detections must be a list of object dictionaries.")
        normalized = []
        appearance_dim = self._appearance_dim
        for detection in detections:
            if not isinstance(detection, dict):
                raise ValueError("Each detection must be a dictionary.")
            item = deepcopy(detection)
            label = item.get("detector_label")
            if not isinstance(label, str) or not label.strip():
                raise ValueError("Each detection needs a nonempty detector_label.")
            item["detector_label"] = label.strip()
            score = _number(item.get("detector_score"), "detector_score")
            if not 0 <= score <= 1:
                raise ValueError("detector_score must be in [0, 1].")
            item["detector_score"] = score
            box = item.get("bbox")
            if not isinstance(box, (tuple, list)) or len(box) != 4:
                raise ValueError("bbox must be [x1, y1, x2, y2] in original-image pixels.")
            box = [_number(value, "bbox coordinate") for value in box]
            if not (0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]):
                raise ValueError("bbox must have positive area and lie within image_size.")
            item["bbox"] = box
            for key in ("matched_concept_id", "matched_concept", "matched_concept_name", "accepted_concept_id", "association_label"):
                if item.get(key) is not None and (
                    not isinstance(item[key], str) or not item[key].strip()
                ):
                    raise ValueError(f"{key} must be a nonempty string or null.")
            if item.get("association_label") is not None:
                item["association_label"] = item["association_label"].strip()
            # CropMatcher uses matched_concept. Accept the earlier name alias
            # at the input boundary without dropping names from track summaries.
            if item.get("matched_concept") is None and item.get("matched_concept_name") is not None:
                item["matched_concept"] = item["matched_concept_name"]
            if item.get("concept_match_status") is not None and (
                not isinstance(item["concept_match_status"], str) or not item["concept_match_status"].strip()
            ):
                raise ValueError("concept_match_status must be a nonempty string or null.")
            for key in ("clip_similarity", "clip_margin", "margin", "clip_global_best_similarity", "clip_global_margin"):
                if item.get(key) is not None:
                    item[key] = _number(item[key], key)
            if item.get("appearance") is not None:
                item["appearance"] = _unit(item["appearance"])
                if appearance_dim is None:
                    appearance_dim = len(item["appearance"])
                if len(item["appearance"]) != appearance_dim:
                    raise ValueError("appearance dimensions must agree across this video.")
            normalized.append(item)
        # Stable ordering makes both first IDs and assignment ties independent
        # of detector output ordering. Identical measurements are indistinguishable.
        normalized.sort(key=lambda item: (
            _association_label(item), tuple(item["bbox"]),
            tuple(item.get("appearance") or ()), -item["detector_score"],
            item.get("matched_concept_id") or "", item["detector_label"],
        ))
        return normalized, size, appearance_dim

    def _cost(self, track: _Track, detection: dict[str, Any], frame_index: int) -> float | None:
        if _association_label(track.detection) != _association_label(detection):
            return None
        elapsed = frame_index - track.last_seen
        a = track.detection["bbox"]
        dx, dy = (speed * elapsed for speed in track.velocity)
        predicted = [a[0] + dx, a[1] + dy, a[2] + dx, a[3] + dy]
        b = detection["bbox"]
        overlap = _iou(predicted, b)
        pa, pb = _center(predicted), _center(b)
        scale = max(hypot(a[2] - a[0], a[3] - a[1]), 1e-12)
        separation = hypot(pa[0] - pb[0], pa[1] - pb[1]) / scale
        if elapsed > 1:
            # Velocity from a small/jittering box can overshoot during a gap.
            # Reassociation may also use the last actual measurement; neither
            # candidate geometry is exported as a new observed position.
            last_center = _center(a)
            overlap = max(overlap, _iou(a, b))
            separation = min(separation, hypot(last_center[0] - pb[0], last_center[1] - pb[1]) / scale)
        if overlap < self.min_iou and separation > self.max_center_distance:
            return None
        appearance_cost = 0.0
        if track.appearance is not None and detection.get("appearance") is not None:
            appearance_cost = max(0.0, min(2.0, 1 - sum(
                left * right for left, right in zip(track.appearance, detection["appearance"])
            )))
            if appearance_cost > self.max_appearance_distance:
                return None
        return (1 - overlap) + 0.5 * separation + 2 * appearance_cost

    @staticmethod
    def _close_gap(track: _Track) -> None:
        if track.pending_gap is not None:
            track.gaps.append(track.pending_gap)
            track.pending_gap = None

    def _terminate(self, track: _Track, frame_index: int, reason: str) -> None:
        self._close_gap(track)
        label = track.detection["detector_label"]
        self._summaries.append({
            "track_id": track.track_id,
            "class": label,
            "detector_label": label,
            "association_label": _association_label(track.detection),
            "matched_concept_id": track.detection.get("matched_concept_id"),
            "matched_concept": track.detection.get("matched_concept"),
            "concept_match_status": track.detection.get("concept_match_status"),
            "accepted_concept_id": track.detection.get("accepted_concept_id"),
            "start_frame": track.first_seen,
            "end_frame": track.last_seen,
            "observed_count": track.observed_count,
            "gaps": deepcopy(track.gaps),
            "terminated_at_frame": frame_index,
            "termination_reason": reason,
        })

    def update(
        self, detections: list[dict[str, Any]], frame_index: int,
        image_size: tuple[int, int],
    ) -> list[dict[str, Any]]:
        """Return this frame's observed and explicitly lost object records."""
        items, size, appearance_dim = self._validate(detections, frame_index, image_size)
        frame_index = int(frame_index)
        alive = sorted(
            (track for track in self._tracks.values() if frame_index - track.last_seen <= self.max_age),
            key=lambda track: track.track_id,
        )
        assignments: dict[int, _Track] = {}
        if alive and items:
            # Imported only when association is needed; offline validation and
            # first-frame detection do not import scipy/its numerical runtime.
            try:
                from scipy.optimize import linear_sum_assignment
            except ImportError as error:
                raise RuntimeError("Object association requires scipy; install requirements.txt.") from error
            impossible = 1e9
            costs = [[
                self._cost(track, item, frame_index) for item in items
            ] for track in alive]
            rows, columns = linear_sum_assignment([
                [impossible if value is None else value for value in row] for row in costs
            ])
            for row, column in zip(rows, columns):
                if costs[int(row)][int(column)] is not None:
                    assignments[int(column)] = alive[int(row)]

        # Validation and the solver complete before mutation, so a bad input
        # cannot age tracks or consume IDs.
        self._image_size, self._appearance_dim = size, appearance_dim
        self._last_frame = frame_index
        for identifier, track in list(self._tracks.items()):
            if frame_index - track.last_seen > self.max_age:
                self._terminate(track, frame_index, "max_age_exceeded")
                del self._tracks[identifier]
        records = []
        seen = set()
        for index, detection in enumerate(items):
            track = assignments.get(index)
            if track is None:
                identifier = f"O{self._next_id:03d}"
                self._next_id += 1
                track = _Track(
                    identifier, detection, frame_index, frame_index,
                    detection.get("appearance"),
                )
                self._tracks[identifier] = track
            else:
                old_center, new_center = _center(track.detection["bbox"]), _center(detection["bbox"])
                elapsed = frame_index - track.last_seen
                track.velocity = tuple((b - a) / elapsed for a, b in zip(old_center, new_center))
                if detection.get("appearance") is not None:
                    if track.appearance is None:
                        track.appearance = detection["appearance"]
                    else:
                        track.appearance = _unit([
                            0.8 * a + 0.2 * b for a, b in zip(track.appearance, detection["appearance"])
                        ])
                self._close_gap(track)
                track.detection = detection
                track.last_seen = frame_index
                track.observed_count += 1
            seen.add(track.track_id)
            record = {key: deepcopy(value) for key, value in detection.items() if key != "appearance"}
            record.update({
                "frame_index": frame_index, "track_id": track.track_id,
                "class": detection["detector_label"], "valid": True, "state": "observed",
                "association_label": _association_label(detection),
            })
            records.append(record)
        for track in self._tracks.values():
            if track.track_id in seen:
                continue
            if track.pending_gap is None:
                track.pending_gap = {"start_frame": frame_index, "end_frame": frame_index, "lost_observations": 1}
            else:
                track.pending_gap["end_frame"] = frame_index
                track.pending_gap["lost_observations"] += 1
            record = {key: deepcopy(value) for key, value in track.detection.items() if key != "appearance"}
            for key in ("clip_similarity", "clip_margin", "margin"):
                if key in record:
                    record[key] = None
            for key in ("clip_global_best_concept_id", "clip_global_best_concept", "clip_global_best_similarity", "clip_global_margin",
                        "raw_compatible_concept_id", "raw_compatible_similarity", "concept_assignment"):
                if key in record:
                    record[f"last_{key}"] = deepcopy(record[key])
                    record[key] = None
            record.update({
                "frame_index": frame_index, "track_id": track.track_id,
                "class": track.detection["detector_label"],
                "bbox": None, "detector_score": None,
                "valid": False, "state": "lost",
                "last_observed_bbox": list(track.detection["bbox"]),
                "last_seen_frame": track.last_seen,
                "last_concept_match_status": track.detection.get("concept_match_status"),
                "last_accepted_concept_id": track.detection.get("accepted_concept_id"),
                "last_association_label": _association_label(track.detection),
                "association_label": None,
                "concept_match_status": "not_observed",
                "accepted_concept_id": None,
            })
            records.append(record)
        return sorted(records, key=lambda record: int(record["track_id"][1:]))

    def finalize(self) -> list[dict[str, Any]]:
        """Close the stream and return independent lifecycle summaries."""
        if not self._closed:
            for track in self._tracks.values():
                self._terminate(track, self._last_frame, "end_of_stream")
            self._tracks.clear()
            self._closed = True
        return deepcopy(sorted(self._summaries, key=lambda item: int(item["track_id"][1:])))

    finish = finalize
