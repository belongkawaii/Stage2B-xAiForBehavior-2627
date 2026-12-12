"""Select one foreground person and filter objects through an explicit 2D ROI.

This uses detector rectangles only. The lower-front rectangle is an image-space
workspace heuristic; it does not estimate gaze, depth, pose, or physical access.
Automatic selection remains conservative when a person's identity is ambiguous.
"""

from __future__ import annotations

from copy import deepcopy
from math import hypot, isfinite, sqrt
from numbers import Integral, Real
from typing import Any


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


def _box(value: Any, name: str, size: tuple[int, int] | None = None) -> list[float]:
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        raise ValueError(f"{name} must be [x1, y1, x2, y2].")
    box = [_finite(item, name) for item in value]
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError(f"{name} must have positive width and height.")
    if size is not None and not (
        0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]
    ):
        raise ValueError(f"{name} must lie within the original image.")
    return box


def _area(box: list[float]) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def _center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _intersection(first: list[float], second: list[float]) -> float:
    return max(0.0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0.0, min(first[3], second[3]) - max(first[1], second[1])
    )


def _iou(first: list[float], second: list[float]) -> float:
    intersection = _intersection(first, second)
    return intersection / (_area(first) + _area(second) - intersection)


class SubjectRegionSelector:
    """Maintain one conservative foreground-person lock for one RGB video.

    ``manual_box`` is a static normalized subject rectangle, not the front ROI.
    Automatic selection favors a large central person and declines near ties.
    Once selected, only nearby similarly sized person detections can update it.
    A lock older than ``max_age`` source-frame intervals is not automatically
    replaced: a new selector/manual box is needed to establish another subject.
    Missing observations never expose the old rectangle as a current front ROI.
    """

    def __init__(self, manual_box: list[float] | None = None, max_age: int = 3):
        if isinstance(max_age, bool) or not isinstance(max_age, Integral) or max_age < 1:
            raise ValueError("max_age must be a positive source-frame interval count.")
        self.max_age = int(max_age)
        if manual_box is not None:
            self.manual_box = _box(manual_box, "manual_box", (1, 1))
        else:
            self.manual_box = None
        self._last_frame: int | None = None
        self._last_seen: int | None = None
        self._last_box: list[float] | None = None
        self._image_size: tuple[int, int] | None = None

    @staticmethod
    def _front(box: list[float], size: tuple[int, int]) -> list[float]:
        width, height = box[2] - box[0], box[3] - box[1]
        return [
            max(0.0, box[0] - 0.12 * width),
            max(0.0, box[1] + 0.20 * height),
            min(float(size[0]), box[2] + 0.12 * width),
            min(float(size[1]), box[3] + 0.15 * height),
        ]

    def _initial(self, people: list[dict[str, Any]], size: tuple[int, int]):
        candidates = []
        width, height = size
        target_center = (width / 2, height * 0.55)
        half_diagonal = hypot(width / 2, height / 2)
        for person in people:
            box = person["bbox"]
            fraction = _area(box) / (width * height)
            center = _center(box)
            # Tiny distant people and extreme edge fragments cannot establish
            # the intended dominant central student on their own.
            if fraction < 0.04 or not 0.10 * width <= center[0] <= 0.90 * width:
                continue
            centrality = max(0.0, 1 - hypot(center[0] - target_center[0], center[1] - target_center[1]) / half_diagonal)
            score = sqrt(fraction) * (0.4 + 0.6 * centrality) * person["detector_score"]
            candidates.append((score, person))
        candidates.sort(key=lambda item: (-item[0], tuple(item[1]["bbox"])))
        if not candidates:
            return None, None, "no_confident_foreground_subject"
        if len(candidates) > 1 and candidates[0][0] < 1.15 * candidates[1][0]:
            return None, None, "ambiguous_foreground_subject"
        return candidates[0][1], candidates[0][0], "foreground_subject_selected"

    def _continued(self, people: list[dict[str, Any]]):
        candidates = []
        previous = self._last_box
        center = _center(previous)
        diagonal = hypot(previous[2] - previous[0], previous[3] - previous[1])
        for person in people:
            box = person["bbox"]
            ratio = _area(box) / _area(previous)
            current = _center(box)
            separation = hypot(current[0] - center[0], current[1] - center[1]) / diagonal
            overlap = _iou(previous, box)
            if not 0.50 <= ratio <= 2.0 or separation > 0.45:
                continue
            if overlap < 0.20 and separation > 0.25:
                continue
            score = overlap - 0.5 * separation + 0.1 * person["detector_score"]
            candidates.append((score, person))
        candidates.sort(key=lambda item: (-item[0], tuple(item[1]["bbox"])))
        if not candidates:
            return None, None, "subject_not_found_near_lock"
        if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.08:
            return None, None, "ambiguous_subject_continuity"
        return candidates[0][1], candidates[0][0], "subject_continuity_confirmed"

    def update(
        self, person_detections: list[dict[str, Any]], frame_index: int,
        image_size: tuple[int, int],
    ) -> dict[str, Any]:
        if isinstance(frame_index, bool) or not isinstance(frame_index, Integral) or frame_index < 0:
            raise ValueError("frame_index must be a nonnegative source-frame integer.")
        if self._last_frame is not None and frame_index <= self._last_frame:
            raise ValueError("frame_index must be strictly increasing.")
        if not isinstance(image_size, (list, tuple)) or len(image_size) != 2 or any(
            isinstance(value, bool) or not isinstance(value, Integral) or value < 1 for value in image_size
        ):
            raise ValueError("image_size must be positive integer (width, height).")
        size = tuple(int(value) for value in image_size)
        if self._image_size is not None and size != self._image_size:
            raise ValueError("The subject must stay in one stable image coordinate system.")
        if not isinstance(person_detections, list):
            raise ValueError("person_detections must be a list.")
        people = []
        for detection in person_detections:
            if not isinstance(detection, dict):
                raise ValueError("Each person detection must be a dictionary.")
            if detection.get("detector_label", "person") != "person":
                raise ValueError("Subject selection accepts only person detections.")
            box = _box(detection.get("bbox"), "person bbox", size)
            score = _finite(detection.get("detector_score"), "detector_score")
            if not 0 <= score <= 1:
                raise ValueError("detector_score must be in [0, 1].")
            # A very weak proposal cannot establish or silently replace a lock.
            if score >= 0.25:
                people.append({"bbox": box, "detector_score": score})
        frame_index = int(frame_index)
        self._last_frame, self._image_size = frame_index, size
        result = {
            "subject_id": "subject_01", "frame_index": frame_index,
            "image_size": list(size), "state": "missing", "valid": False,
            "bbox": None, "front_region": None,
            "selection_method": "foreground_size_center" if self._last_box is None else "locked_spatial_continuity",
            "front_region_policy": "2d_lower_front_bbox_heuristic_not_gaze_or_depth",
            "person_detection_count": len(person_detections),
        }
        if self.manual_box is not None:
            box = [self.manual_box[index] * size[index % 2] for index in range(4)]
            result.update(
                state="manual", valid=True, bbox=box, front_region=self._front(box, size),
                selection_method="manual_normalized_box", reason="manual_subject_box",
            )
            return result
        if self._last_box is not None and frame_index - self._last_seen > self.max_age:
            person, score, reason = None, None, "subject_lock_expired"
        elif not people:
            person, score, reason = None, None, "no_person_detected"
        elif self._last_box is None:
            person, score, reason = self._initial(people, size)
        else:
            person, score, reason = self._continued(people)
        result["reason"] = reason
        if person is not None:
            self._last_box, self._last_seen = person["bbox"], frame_index
            result.update(
                state="observed", valid=True, bbox=list(self._last_box),
                front_region=self._front(self._last_box, size),
                detector_score=person["detector_score"], selection_score=score,
            )
        elif self._last_box is not None:
            result.update(
                last_observed_bbox=list(self._last_box), last_seen_frame=self._last_seen,
                frames_since_last_observed=frame_index - self._last_seen,
            )
        return result


def filter_front_objects(
    detections: list[dict[str, Any]], subject: dict[str, Any], min_overlap: float = 0.5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep boxes whose center and sufficient area lie in the current front ROI.

    The overlap denominator is the object area, not ROI area or IoU. A missing
    subject rejects every object, including when historical subject boxes exist.
    Both lists contain detached copies and rejection records explain the filter.
    """
    minimum = _finite(min_overlap, "min_overlap")
    if not 0 <= minimum <= 1:
        raise ValueError("min_overlap must be in [0, 1].")
    if not isinstance(detections, list) or not isinstance(subject, dict):
        raise ValueError("detections must be a list and subject must be a dictionary.")
    region = _box(subject.get("front_region"), "front_region") if subject.get("valid") is True else None
    identifier = subject.get("subject_id", "subject_01")
    kept, rejected = [], []
    for detection in detections:
        if not isinstance(detection, dict):
            raise ValueError("Each object detection must be a dictionary.")
        box = _box(detection.get("bbox"), "object bbox")
        record = deepcopy(detection)
        overlap = _intersection(box, region) / _area(box) if region is not None else 0.0
        record.update(subject_id=identifier, subject_region_overlap=overlap)
        if region is None:
            reason = "subject_region_unavailable"
        else:
            center = _center(box)
            if not (region[0] <= center[0] <= region[2] and region[1] <= center[1] <= region[3]):
                reason = "object_center_outside_front_region"
            elif overlap < minimum:
                reason = "insufficient_subject_region_overlap"
            else:
                kept.append(record)
                continue
        record["rejection_reason"] = reason
        rejected.append(record)
    return kept, rejected
