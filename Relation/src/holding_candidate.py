"""Turn a clip's hand/object tracking CSV into frame labels and holding intervals."""

import argparse
import csv
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from math import hypot, isfinite
from pathlib import Path
from statistics import median


NEAR_DISTANCE = 0.15
WINDOW_MS = 500
MIN_NEAR_FRACTION = 0.80
MOTION_STEP_MS = 100
MIN_MOTION = 0.03
MAX_MOTION_DIFFERENCE = 0.50
MIN_MOVING_STEPS = 2
MIN_AGREEING_FRACTION = 0.70

PAIR_FIELDS = ("object_track_id", "object_class", "hand")
MEASUREMENT_FIELDS = (
    "hand_x", "hand_y", "xmin", "ymin", "xmax", "ymax", "distance_px", "body_scale_px",
)
INPUT_FIELDS = (
    "frame_idx", "time_ms", *PAIR_FIELDS, *MEASUREMENT_FIELDS, "hand_valid", "object_valid",
)
FRAME_FIELDS = (
    "frame_idx", "time_ms", *PAIR_FIELDS, "d_norm", "near", "persistent",
    "motion_agreement", "holding_candidate",
)
SEGMENT_FIELDS = (
    *PAIR_FIELDS, "relation", "start_frame", "end_frame", "start_ms", "end_ms", "frame_count",
)


@dataclass(frozen=True)
class Evidence:
    hand: tuple[float, float]
    object_center: tuple[float, float]
    d_norm: float
    body_scale: float


@dataclass(frozen=True)
class Frame:
    index: int
    time_ms: float
    object_class: str
    evidence: Evidence | None


def read_evidence(row):
    flags = (row["hand_valid"].strip(), row["object_valid"].strip())
    if any(flag not in ("0", "1") for flag in flags):
        raise ValueError("hand_valid and object_valid must be 0 or 1")
    if "0" in flags:
        return None

    values = [row[field].strip() for field in MEASUREMENT_FIELDS]
    if not all(values):
        return None
    measurements = [float(value) for value in values]
    if not all(map(isfinite, measurements)):
        return None
    hand_x, hand_y, xmin, ymin, xmax, ymax, distance, scale = measurements
    if scale <= 0 or distance < 0 or xmax <= xmin or ymax <= ymin:
        return None
    return Evidence(
        hand=(hand_x, hand_y),
        object_center=((xmin + xmax) / 2, (ymin + ymax) / 2),
        d_norm=distance / scale,
        body_scale=scale,
    )


def read_pairs(path):
    pairs = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        missing = set(INPUT_FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
        for row in reader:
            try:
                if None in row or any(row[field] is None for field in INPUT_FIELDS):
                    raise ValueError("row does not match the CSV header")
                index = int(row["frame_idx"])
                time_ms = float(row["time_ms"])
                track_id = row["object_track_id"].strip()
                hand = row["hand"].strip()
                if index < 0 or not isfinite(time_ms) or time_ms < 0:
                    raise ValueError("frame_idx and time_ms must be nonnegative and finite")
                if not track_id or not hand:
                    raise ValueError("object_track_id and hand are required, including on invalid frames")
                frame = Frame(index, time_ms, row["object_class"].strip(), read_evidence(row))
                pairs[track_id, hand].append(frame)
            except ValueError as error:
                raise ValueError(f"CSV line {reader.line_num}: {error}") from error
    return pairs


def motion_counts(times, window):
    scale = median(evidence.body_scale for evidence in window)
    # Use the last available frame at or before each 100 ms target.
    anchor_times = range(MOTION_STEP_MS, WINDOW_MS + 1, MOTION_STEP_MS)
    anchors = [bisect_right(times, times[-1] - offset) - 1 for offset in reversed(anchor_times)]
    anchors.append(len(times) - 1)
    moving_steps = agreeing_steps = 0
    for previous, current in zip(anchors, anchors[1:]):
        before, after = window[previous], window[current]
        hand_dx = after.hand[0] - before.hand[0]
        hand_dy = after.hand[1] - before.hand[1]
        object_dx = after.object_center[0] - before.object_center[0]
        object_dy = after.object_center[1] - before.object_center[1]
        movement = max(hypot(hand_dx, hand_dy), hypot(object_dx, object_dy))
        if movement < MIN_MOTION * scale:
            continue
        moving_steps += 1
        difference = hypot(hand_dx - object_dx, hand_dy - object_dy)
        agreeing_steps += difference <= MAX_MOTION_DIFFERENCE * movement

    return moving_steps, agreeing_steps


def motion_agrees(times, window):
    moving_steps, agreeing_steps = motion_counts(times, window)
    if moving_steps < MIN_MOVING_STEPS:
        return None
    return agreeing_steps / moving_steps >= MIN_AGREEING_FRACTION


def proximity_fraction(window):
    return sum(item.d_norm <= NEAR_DISTANCE for item in window) / len(window)


def evidence_windows(track_id, hand, frames):
    """Yield each frame with its complete, uninterrupted 500 ms window if available."""
    frames.sort(key=lambda frame: frame.index)
    times = [frame.time_ms for frame in frames]
    valid_since = 0
    for offset, frame in enumerate(frames):
        if offset:
            previous = frames[offset - 1]
            if frame.index <= previous.index or frame.time_ms <= previous.time_ms:
                raise ValueError(f"Duplicate frame or non-increasing timestamp for track {track_id}, hand {hand}")
            if frame.index != previous.index + 1:
                valid_since = offset

        if frame.evidence is None:
            valid_since = offset + 1
            yield frame, (), ()
            continue
        start = bisect_right(times, frame.time_ms - WINDOW_MS, hi=offset) - 1
        if start < valid_since:
            yield frame, (), ()
            continue
        stop = offset + 1
        yield frame, times[start:stop], [item.evidence for item in frames[start:stop]]


def label_pair(track_id, hand, frames):
    for frame, times, window in evidence_windows(track_id, hand, frames):
        distance = frame.evidence.d_norm if frame.evidence is not None else None
        near = distance <= NEAR_DISTANCE if distance is not None else None
        persistent = motion = None
        if window:
            persistent = proximity_fraction(window) >= MIN_NEAR_FRACTION
            motion = motion_agrees(times, window)

        predicates = (near, persistent, motion)
        holding = False if False in predicates else None if None in predicates else True
        row = dict(
            frame_idx=frame.index, time_ms=frame.time_ms, object_track_id=track_id,
            object_class=frame.object_class, hand=hand, d_norm=distance,
        )
        for field, value in zip(FRAME_FIELDS[-4:], (*predicates, holding)):
            row[field] = "Unknown" if value is None else str(value)
        yield row


def holding_segments(rows):
    for state, group in groupby(rows, key=lambda row: row["holding_candidate"]):
        if state != "True":
            continue
        segment = list(group)
        first, last = segment[0], segment[-1]
        yield dict(
            object_track_id=first["object_track_id"], object_class=first["object_class"],
            hand=first["hand"], relation="Holding candidate", start_frame=first["frame_idx"],
            end_frame=last["frame_idx"], start_ms=first["time_ms"], end_ms=last["time_ms"],
            frame_count=len(segment),
        )


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
