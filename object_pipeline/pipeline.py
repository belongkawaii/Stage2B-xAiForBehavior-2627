"""Orchestrate the Object branch and export frame-level evidence for downstream use."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import time

from .artifacts import draw_frame, file_hash, save_contact_sheet, write_json
from .candidates import detector_coverage, load_candidates, select_tracking_candidates
from .detector import EfficientDetDetector, box_iou
from .matcher import CropMatcher
from .sources import IMAGE_EXTENSIONS, open_source
from .subject import SubjectRegionSelector, filter_front_objects
from .tracking import ObjectTracker
from .yolo_detector import YoloDetector
from .grounded_detector import GroundedDetector


def select_inputs(args) -> list[tuple[str, Path]]:
    if args.video:
        selected = [(path.stem, path.expanduser().resolve()) for path in args.video]
        if any(not path.is_file() for _, path in selected):
            raise ValueError("Every --video input must be an existing video file.")
    elif args.clip:
        selected = [(f"{path.resolve().parent.name}/{path.name}", path.expanduser().resolve()) for path in args.clip]
        if any(not path.is_dir() for _, path in selected):
            raise ValueError("Every --clip input must be an existing numbered RGB frame folder.")
    else:
        dataset = args.dataset.resolve()
        if not dataset.is_dir():
            raise ValueError(f"Dataset folder does not exist: {dataset}")
        if args.video_id:
            selected = []
            for identifier in args.video_id:
                path = (dataset / identifier).resolve()
                if not path.is_relative_to(dataset) or not path.is_dir():
                    raise ValueError(f"Clip ID must resolve to a folder inside --dataset: {identifier}")
                selected.append((path.relative_to(dataset).as_posix(), path))
        else:
            folders = {path.parent for path in dataset.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS}
            selected = [(path.relative_to(dataset).as_posix(), path) for path in sorted(folders)]
    identifiers = [identifier for identifier, _ in selected]
    paths = [path for _, path in selected]
    if not selected or len(set(identifiers)) != len(identifiers) or len(set(paths)) != len(paths):
        raise ValueError("Select at least one source, with unique source paths and video IDs.")
    return selected


def accept_match(record: dict, args) -> dict:
    result = dict(record)
    if not result.get("valid", True):
        match_status = "not_observed"
    elif result.get("matched_concept_id") is None:
        match_status = "unmapped_detector_class"
    elif args.min_clip_similarity is not None and result["clip_similarity"] < args.min_clip_similarity:
        match_status = "below_similarity_cutoff"
    elif result.get("clip_margin") is not None and result["clip_margin"] < args.min_clip_margin:
        match_status = "ambiguous"
    elif result.get("clip_global_best_concept_id") is None:
        match_status = "missing_global_verification"
    elif result.get("clip_global_margin") is not None and result["clip_global_margin"] < args.min_global_margin:
        match_status = "other_concept_better"
    else:
        match_status = "matched"
    result["concept_match_status"] = match_status
    result["accepted_concept_id"] = result.get("matched_concept_id") if match_status == "matched" else None
    return result


def public_record(record: dict, width: int, height: int, args) -> dict:
    result = accept_match({key: value for key, value in record.items() if key != "appearance"}, args)
    result["class"] = result.get("matched_concept") or result["detector_label"]
    if not result.get("valid", True):
        result["subject_region_overlap"] = None
        for key in ("clip_global_best_similarity", "clip_global_margin"):
            result[key] = None
    box = result.get("bbox")
    result["bbox_normalized"] = (
        [box[0] / width, box[1] / height, box[2] / width, box[3] / height] if box is not None else None
    )
    return result


def deduplicate_verified(detections: list[dict], threshold: float) -> tuple[list[dict], int]:
    """One measured box per accepted instance after detector-label correction.

    Raw Bottle/Cup proposals can become the same verified Bottle. Suppress their
    duplicate crop boxes before they can receive two separate track IDs. A
    nested partial proposal can have low IoU, so also suppress when at least
    85% of the smaller same-concept box is contained in the other measurement.
    The retained box is unchanged; this is suppression, not box fusion.
    """
    def duplicate(first, second):
        if first["accepted_concept_id"] != second["accepted_concept_id"]:
            return False
        a, b = first["bbox"], second["bbox"]
        if box_iou(a, b) >= threshold:
            return True
        intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
            0.0, min(a[3], b[3]) - max(a[1], b[1])
        )
        smaller_area = min((a[2] - a[0]) * (a[3] - a[1]),
                           (b[2] - b[0]) * (b[3] - b[1]))
        return smaller_area > 0 and intersection / smaller_area >= 0.85

    kept = []
    for item in sorted(detections, key=lambda value: (-value["detector_score"], -value["clip_similarity"], value["bbox"])):
        if not any(duplicate(item, other) for other in kept):
            kept.append(item)
    return kept, len(detections) - len(kept)


def _package_versions() -> dict:
    packages = {}
    for name in ("torch", "torchvision", "ultralytics", "transformers", "Pillow", "numpy", "scipy", "opencv-python", "mediapipe"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return packages


def _config(args) -> dict:
    return {
        key: str(value) if isinstance(value, Path) else [str(x) for x in value] if isinstance(value, list) else value
        for key, value in vars(args).items()
    }


def run_pipeline(args, *, detector_factory=None, matcher_factory=CropMatcher,
                 tracker_factory=ObjectTracker, subject_factory=SubjectRegionSelector) -> Path:
    selected = select_inputs(args)
    vocabulary = load_candidates(args.candidates)
    candidates = select_tracking_candidates(vocabulary, args.include_concept)
    active_ids = {candidate["concept_id"] for candidate in candidates}
    if not args.object_model.exists() or not args.clip_model.is_dir():
        raise ValueError("Provide an existing local detector checkpoint and CLIP model directory.")
    # Models are shared read-only. All writes, including failures, remain in the new run.
    output = args.output
    root = args.sandbox_root.resolve()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(root / ".yolo_config"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    if output.exists() or output == root or not output.is_relative_to(root):
        raise ValueError("Output must be a new subdirectory inside VLM_RelationNew.")
    output.mkdir(parents=True)
    start = time.monotonic()
    manifest = {
        "schema_version": "1.2", "artifact_type": "rgb_object_tracking_run", "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": _config(args), "packages": _package_versions(),
        "source_vocabulary_sha256": file_hash(args.candidates),
        "reuse_manifest": "reused_sources.json in the sandbox root",
        "coordinate_policy": "xyxy original RGB pixels; no pose normalization or resizing of exported boxes",
        "timing_policy": "source frame index retained; timestamps null unless FPS is known; skipped frames unobserved",
        "identity_policy": "video-local IDs; motion and crop appearance association, no guaranteed long-term re-identification",
        "source_count": len(selected), "completed_source_count": 0,
        "tracking_policy": {
            "important_concepts": [candidate["concept"] for candidate in candidates],
            "excluded_concepts": [candidate["concept"] for candidate in vocabulary if candidate["concept_id"] not in active_ids],
            "requires_current_subject": True, "front_region_policy": "2D subject-front workspace heuristic, not 3D depth or gaze",
            "requires_accepted_clip_match": True, "min_clip_similarity": args.min_clip_similarity,
            "min_global_margin": args.min_global_margin, "front_min_overlap": args.front_overlap,
            "verified_nms_iou": getattr(args, "verified_nms_iou", 0.35),
        },
    }
    write_json(output / "run_manifest.json", manifest)
    write_json(output / "object_candidates.json", {"Object": candidates})
    clips = []
    try:
        import torch

        torch.set_num_threads(args.threads)
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("--device cuda requested but CUDA is unavailable in this Python environment.")
        # Full vocabulary includes disabled concepts as visual distractors, never as track candidates.
        matcher = matcher_factory(args.clip_model, vocabulary, device=args.device, batch_size=args.batch_size)
        manifest["clip_model_files_sha256"] = {
            path.name: file_hash(path) for path in sorted(args.clip_model.iterdir()) if path.is_file()
        }
        manifest["pipeline_source_sha256"] = {
            str(path.relative_to(root)): file_hash(path)
            for path in sorted((root / "object_pipeline").glob("*.py"))
        }
        factory = detector_factory or {"grounded": GroundedDetector, "yolo": YoloDetector,
                                       "efficientdet": EfficientDetDetector}[args.detector]
        detector_options = dict(threshold=args.detection_threshold, nms_iou=args.nms_iou, tile_size=args.tile_size)
        if args.detector in {"yolo", "grounded"}:
            deps = args.yolo_deps if args.yolo_deps.is_dir() else None
            detector_options.update(imgsz=args.detector_imgsz,
                                    device=args.device if args.detector_device == "auto" else args.detector_device)
        else:
            deps = args.mediapipe_deps if args.mediapipe_deps.is_dir() else None
        with factory(args.object_model, deps, **detector_options) as detector:
            detector_info = detector.metadata()
            coverage = detector_coverage(candidates, detector_info["supported_detector_labels"])
            manifest["detector"] = detector_info
            write_json(output / "detector_coverage.json", coverage)
            if coverage["unsupported_concepts"]:
                print("No direct detector proposals for: " + ", ".join(coverage["unsupported_concepts"]), flush=True)
            allowed = {label for candidate in candidates for label in candidate["detector_labels"]}
            for number, (video_id, path) in enumerate(selected, start=1):
                directory = output / "clips" / f"{number:04d}"
                directory.mkdir(parents=True)
                tracker = tracker_factory(max_age=args.max_age, min_iou=args.min_iou,
                                          max_center_distance=args.max_center_distance,
                                          max_appearance_distance=args.max_appearance_distance)
                subject_selector = subject_factory(manual_box=args.subject_box, max_age=args.max_age)
                frame_count = observed = lost = 0
                seen_ids, counts = set(), Counter()
                rejection_counts = Counter()
                tiles, writer = [], None
                partial = directory / "frames.jsonl.partial"
                with open_source(path, stride=args.stride, fps=args.fps, max_frames=args.max_frames) as source:
                    source_info = dict(source.metadata)
                    if args.annotated_video and source_info["fps"] is None:
                        raise ValueError("Annotated video needs known FPS. Supply --fps for an RGB frame folder.")
                    total = source_info.get("selected_frame_count") or (
                        math.ceil(source_info["total_source_frames"] / args.stride)
                        if source_info.get("total_source_frames") else 6
                    )
                    interval = max(1, total // 6)
                    try:
                        with partial.open("w", encoding="utf-8") as stream:
                            for packet in source:
                                image = packet.image
                                try:
                                    raw = detector.detect(image)
                                    subject = subject_selector.update([item for item in raw if item["detector_label"] == "person"],
                                                                      packet.frame_index, image.size)
                                    detections = [item for item in raw if item["detector_label"] in allowed and item["detector_label"] != "person"]
                                    rejected = Counter({"not_important_concept": sum(item["detector_label"] not in allowed
                                                                                   for item in raw if item["detector_label"] != "person")})
                                    front_objects, outside = filter_front_objects(detections, subject, min_overlap=args.front_overlap)
                                    rejected.update(item["rejection_reason"] for item in outside)
                                    evaluated = [accept_match(item, args) for item in matcher.match(image, front_objects)]
                                    matched = []
                                    for item in evaluated:
                                        if (item["accepted_concept_id"] in active_ids
                                                and item.get("clip_global_best_concept_id") in active_ids):
                                            matched.append(item)
                                        else:
                                            rejected[item["concept_match_status"] if item["concept_match_status"] != "matched" else "inactive_visual_concept"] += 1
                                    matched, duplicates = deduplicate_verified(matched, getattr(args, "verified_nms_iou", 0.35))
                                    if duplicates:
                                        rejected["duplicate_verified_box"] += duplicates
                                    rejection_counts.update(rejected)
                                    records = [public_record(item, image.width, image.height, args)
                                               for item in tracker.update(matched, packet.frame_index, image.size)]
                                    frame = {
                                        "frame_index": packet.frame_index, "timestamp_seconds": packet.timestamp_seconds,
                                        "frame_name": packet.source_name, "image_size": list(image.size),
                                        "subject": subject, "filter_rejection_counts": dict(rejected), "objects": records,
                                    }
                                    stream.write(json.dumps(frame, ensure_ascii=False, allow_nan=False) + "\n")
                                    current = [item for item in records if item["valid"]]
                                    observed += len(current)
                                    lost += len(records) - len(current)
                                    seen_ids.update(item["track_id"] for item in current)
                                    counts.update(item["class"] for item in current)
                                    if args.preview or args.annotated_video:
                                        painted = draw_frame(image, records, packet.frame_index)
                                        if args.preview and len(tiles) < 6 and frame_count % interval == 0:
                                            tiles.append(painted.copy())
                                        if args.annotated_video:
                                            import cv2
                                            import numpy as np

                                            if writer is None:
                                                writer = cv2.VideoWriter(str(directory / "annotated.mp4"),
                                                                         cv2.VideoWriter_fourcc(*"mp4v"),
                                                                         source_info["fps"] / args.stride, image.size)
                                                if not writer.isOpened():
                                                    raise RuntimeError("OpenCV cannot create annotated.mp4 with mp4v.")
                                            writer.write(cv2.cvtColor(np.asarray(painted), cv2.COLOR_RGB2BGR))
                                        painted.close()
                                    frame_count += 1
                                    if frame_count % 25 == 0:
                                        print(f"[{number}/{len(selected)}] {video_id}: {frame_count} sampled frames", flush=True)
                                finally:
                                    image.close()
                    finally:
                        if writer is not None:
                            writer.release()
                    source_info.update(source.metadata)
                if frame_count == 0:
                    raise ValueError(f"No RGB frames processed: {video_id}")
                partial.replace(directory / "frames.jsonl")
                tracks = [{**item, "class": item.get("matched_concept") or item["class"]} for item in tracker.finalize()]
                write_json(directory / "tracks.json", {"video_id": video_id, "track_id_scope": "video_local", "tracks": tracks})
                if args.preview:
                    save_contact_sheet(directory / "preview.jpg", tiles)
                    for tile in tiles:
                        tile.close()
                clip = {
                    "video_id": video_id, "source": source_info,
                    "frame_count": frame_count, "track_count": len(seen_ids),
                    "observed_object_count": observed, "lost_object_count": lost,
                    "class_observation_counts": dict(counts),
                    "filter_rejection_counts": dict(rejection_counts),
                    "frames_file": (directory / "frames.jsonl").relative_to(output).as_posix(),
                    "tracks_file": (directory / "tracks.json").relative_to(output).as_posix(),
                    "preview_file": (directory / "preview.jpg").relative_to(output).as_posix() if args.preview else None,
                    "annotated_video_file": (directory / "annotated.mp4").relative_to(output).as_posix() if args.annotated_video else None,
                    "annotated_video_timing": "constant-rate sampled playback; JSONL retains source timing" if args.annotated_video else None,
                }
                clips.append(clip)
                write_json(output / "object_tracks.json", {
                    "schema_version": "1.2", "artifact_type": "rgb_object_tracks", "status": "running",
                    "bbox_format": "xyxy", "coordinate_space": "original_image_pixels",
                    "class_source": "accepted Object concept name; raw detector_label stored separately",
                    "tracking_policy": manifest["tracking_policy"],
                    "track_id_scope": "video_local; use (video_id, track_id) as a unique identity",
                    "lost_policy": "valid=false and bbox=null; last observed box is historical evidence only",
                    "object_order": candidates, "clips": clips,
                })
                manifest["completed_source_count"] = len(clips)
                write_json(output / "run_manifest.json", manifest)
                print(f"[{number}/{len(selected)}] {video_id}: {frame_count} frames, {len(seen_ids)} tracks, {observed} detections", flush=True)
        index_path = output / "object_tracks.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        write_json(index_path, {**index, "status": "completed"})
        manifest.update(status="completed", matcher=matcher.metadata(), packages=_package_versions(),
                        finished_at_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=round(time.monotonic() - start, 3))
        write_json(output / "run_manifest.json", manifest)
        return index_path
    except BaseException as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}",
                        elapsed_seconds=round(time.monotonic() - start, 3))
        write_json(output / "run_manifest.json", manifest)
        index_path = output / "object_tracks.json"
        if index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            write_json(index_path, {**index, "status": "failed"})
        raise
