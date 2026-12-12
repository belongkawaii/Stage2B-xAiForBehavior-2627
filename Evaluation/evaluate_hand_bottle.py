"""Compare held-bottle tracks using approximate manual visible-bottle boxes.

This diagnostic is not an official dataset ground-truth evaluation. It scores
only the explicitly annotated reference frames, even for a dense source video.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from math import isfinite
from pathlib import Path


REFERENCE_TYPE = "manual_approximate_visible_bottle_boxes"
REFERENCE_NOTICE = (
    "Approximate manually drawn boxes for the visible moving/held bottle; "
    "not official dataset ground truth or a general object-detection benchmark."
)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


def _box(value, name, size):
    if not isinstance(value, (list, tuple)) or len(value) != 4 or any(
        isinstance(number, bool) or not isinstance(number, (int, float)) or not isfinite(number)
        for number in value
    ):
        raise ValueError(f"{name} must be a finite xyxy rectangle.")
    box = [float(number) for number in value]
    if not (0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]):
        raise ValueError(f"{name} must have positive area and lie within image_size.")
    return box


def _iou(first, second):
    intersection = max(0.0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0.0, min(first[3], second[3]) - max(first[1], second[1])
    )
    union = ((first[2] - first[0]) * (first[3] - first[1])
             + (second[2] - second[0]) * (second[3] - second[1]) - intersection)
    return intersection / union


def validate_reference(reference):
    if not isinstance(reference, dict) or reference.get("reference_type") != REFERENCE_TYPE:
        raise ValueError(f"reference_type must explicitly be {REFERENCE_TYPE!r}.")
    video_id = reference.get("video_id")
    if not isinstance(video_id, str) or not video_id.strip():
        raise ValueError("Reference needs a nonempty video_id.")
    aliases = reference.get("input_aliases", [])
    if not isinstance(aliases, list) or any(not isinstance(alias, str) or not alias.strip() for alias in aliases):
        raise ValueError("input_aliases must be a list of nonempty video IDs.")
    size = reference.get("image_size")
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise ValueError("Reference image_size must be [width, height].")
    size = [_integer(value, "image_size", 1) for value in size]
    annotations = reference.get("annotations")
    if not isinstance(annotations, list) or not annotations:
        raise ValueError("Reference annotations must be a nonempty list.")
    normalized, seen = [], set()
    for annotation in annotations:
        if not isinstance(annotation, dict):
            raise ValueError("Each annotation must be a dictionary.")
        index = _integer(annotation.get("frame_index"), "annotation.frame_index", 1)
        if index in seen:
            raise ValueError(f"Duplicate reference frame: {index}.")
        seen.add(index)
        normalized.append({"frame_index": index, "bbox": _box(annotation.get("bbox"), "reference bbox", size)})
    return {**reference, "image_size": size, "annotations": sorted(normalized, key=lambda item: item["frame_index"])}


def _source_index(reference, reference_frame, source_type):
    if source_type == "frame_folder":
        return reference_frame
    if source_type != "video":
        raise ValueError("Clip source_type must be 'video' or 'frame_folder'.")
    alignment = reference.get("video_alignment")
    if not isinstance(alignment, dict):
        raise ValueError("A video source requires explicit reference video_alignment.")
    offset = _integer(alignment.get("native_frame_offset"), "native_frame_offset")
    stride = _integer(alignment.get("native_frame_stride"), "native_frame_stride", 1)
    fps = alignment.get("native_fps")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not isfinite(fps) or fps <= 0:
        raise ValueError("native_fps must be finite and positive.")
    return offset + stride * (reference_frame - 1)


def _clip_and_frames(reference, index_path):
    index = _read_json(index_path)
    if not isinstance(index, dict) or index.get("status") != "completed" or not isinstance(index.get("clips"), list):
        raise ValueError(f"Evaluate only a completed object_tracks.json index: {index_path}")
    aliases = {value.strip().replace("\\", "/") for value in [reference["video_id"], *reference.get("input_aliases", [])]}
    matches = [clip for clip in index["clips"] if isinstance(clip, dict)
               and str(clip.get("video_id", "")).replace("\\", "/") in aliases]
    if len(matches) != 1:
        raise ValueError(f"Expected one matching source for {reference['video_id']!r}; found {len(matches)} in {index_path}")
    clip = matches[0]
    filename = clip.get("frames_file")
    if not isinstance(filename, str) or not filename:
        raise ValueError("Selected clip needs frames_file.")
    frames_path = (index_path.parent / filename).resolve()
    if not frames_path.is_relative_to(index_path.parent.resolve()):
        raise ValueError("frames_file must stay inside its object-tracking run.")
    frames = {}
    for number, line in enumerate(frames_path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        frame = json.loads(line)
        if not isinstance(frame, dict) or not isinstance(frame.get("objects"), list):
            raise ValueError(f"Invalid frame record at {frames_path}:{number}")
        frame_index = _integer(frame.get("frame_index"), "source frame_index")
        if frame_index in frames:
            raise ValueError(f"Duplicate source frame: {frame_index}.")
        frames[frame_index] = frame
    return clip, frames_path, frames


def evaluate_index(reference, index_path: Path, iou_threshold=0.25):
    """Score reference boxes against one run, never against table-bottle counts."""
    if isinstance(iou_threshold, bool) or not isinstance(iou_threshold, (int, float)) or not isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be in (0, 1].")
    reference = validate_reference(reference)
    index_path = Path(index_path).expanduser().resolve()
    clip, frames_path, frames = _clip_and_frames(reference, index_path)
    source = clip.get("source", {})
    source_type = source.get("source_type")
    frame_results = []
    track_counts = Counter()
    longest = current = 0
    previous_reference_frame = None
    evaluated_source_indices = set()
    for annotation in reference["annotations"]:
        reference_index = annotation["frame_index"]
        source_index = _source_index(reference, reference_index, source_type)
        evaluated_source_indices.add(source_index)
        frame = frames.get(source_index)
        candidates = []
        if frame is not None:
            if frame.get("image_size") != reference["image_size"]:
                raise ValueError(f"Reference/source dimensions differ at source frame {source_index}.")
            for item in frame["objects"]:
                if (not isinstance(item, dict) or item.get("valid") is not True
                        or item.get("state") != "observed"
                        or str(item.get("class", "")).casefold() != "bottle"):
                    continue
                box = _box(item.get("bbox"), "observed Bottle bbox", reference["image_size"])
                identifier = item.get("track_id")
                if not isinstance(identifier, str) or not identifier:
                    raise ValueError("Every observed Bottle needs a track_id.")
                candidates.append((_iou(annotation["bbox"], box), identifier, box))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        best = candidates[0] if candidates else None
        matched = best is not None and best[0] >= iou_threshold
        if matched:
            track_counts[best[1]] += 1
            current = current + 1 if previous_reference_frame == reference_index - 1 else 1
            longest = max(longest, current)
        else:
            current = 0
        previous_reference_frame = reference_index
        frame_results.append({
            "reference_frame_index": reference_index,
            "source_frame_index": source_index,
            "source_frame_available": frame is not None,
            "reference_bbox": annotation["bbox"],
            "matched": matched,
            "best_iou": best[0] if best is not None else 0.0,
            "matched_track_id": best[1] if matched else None,
            "matched_bbox": best[2] if matched else None,
        })
    matched_count = sum(item["matched"] for item in frame_results)
    largest_count = max(track_counts.values(), default=0)
    processed_source_count = len(frames)
    return {
        "index_path": str(index_path), "frames_path": str(frames_path),
        "video_id": clip["video_id"], "source_type": source_type,
        "reference_type": REFERENCE_TYPE, "reference_notice": REFERENCE_NOTICE,
        "iou_threshold": iou_threshold,
        "evaluated_frames": len(frame_results), "matched_frames": matched_count,
        "missed_frame_count": len(frame_results) - matched_count,
        "missed_frames": [item["reference_frame_index"] for item in frame_results if not item["matched"]],
        "matched_reference_frames": [item["reference_frame_index"] for item in frame_results if item["matched"]],
        "reference_frame_coverage": matched_count / len(frame_results),
        "matched_track_ids": list(track_counts), "matched_track_count": len(track_counts),
        "matched_frames_per_track": dict(track_counts),
        "longest_consecutive_reference_run": longest,
        "largest_track_share": largest_count / matched_count if matched_count else 0.0,
        "largest_track_share_denominator": "matched reference frames only",
        "largest_track_reference_coverage": largest_count / len(frame_results),
        "source_processed_frame_count": processed_source_count,
        "source_reported_total_frames": source.get("total_source_frames"),
        "source_frames_outside_reference": len(set(frames) - evaluated_source_indices),
        "reference_frames_without_source_observation": sum(not item["source_frame_available"] for item in frame_results),
        "dense_source_coverage_evaluated": False,
        "coverage_denominator_policy": "Only annotated reference frames; additional native frames do not increase this metric.",
        "frame_results": frame_results,
    }


def compare_runs(reference_path: Path, baseline_path: Path, improved_path: Path, iou_threshold=0.25):
    reference_path = Path(reference_path).expanduser().resolve()
    reference = validate_reference(_read_json(reference_path))
    baseline = evaluate_index(reference, baseline_path, iou_threshold)
    improved = evaluate_index(reference, improved_path, iou_threshold)
    return {
        "schema_version": "1.0", "artifact_type": "approximate_held_bottle_comparison",
        "reference_path": str(reference_path),
        "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        "reference_type": REFERENCE_TYPE, "reference_notice": REFERENCE_NOTICE,
        "baseline": baseline, "improved": improved,
        "difference": {
            "matched_frames": improved["matched_frames"] - baseline["matched_frames"],
            "reference_frame_coverage": improved["reference_frame_coverage"] - baseline["reference_frame_coverage"],
            "longest_consecutive_reference_run": improved["longest_consecutive_reference_run"] - baseline["longest_consecutive_reference_run"],
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--improved", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = compare_runs(args.reference, args.baseline, args.improved)
        output = args.output.expanduser().resolve()
        inputs = {args.reference.expanduser().resolve()}
        for run in (result["baseline"], result["improved"]):
            inputs.update((Path(run["index_path"]), Path(run["frames_path"])))
        if output in inputs:
            raise ValueError("Evaluation output must not overwrite a reference or source artifact.")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Bottle evaluation failed: {error}\n")
    print(f"Approximate reference matches: {result['baseline']['matched_frames']}/{result['baseline']['evaluated_frames']} -> "
          f"{result['improved']['matched_frames']}/{result['improved']['evaluated_frames']}; report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
