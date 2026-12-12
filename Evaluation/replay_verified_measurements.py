"""Reverify recorded detector measurements with the CURRENT Object pipeline.

Only observed, accepted measurements retained by a completed Grounding DINO run
are available. Rejected/raw proposals and unselected people cannot be recovered.
This utility performs no new detector inference: it reloads real source images,
re-encodes CLIP crops, and recomputes current filtering, semantic NMS and tracks.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from math import isfinite
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PATH_KEYS = {"dataset", "candidates", "object_model", "yolo_deps", "mediapipe_deps", "clip_model", "sandbox_root", "output"}
MEASUREMENT_KEYS = {"bbox", "detector_label", "detector_score", "detector_view", "grounding_prompt"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def pixel_digest(image):
    if image.mode == "RGB":
        return hashlib.sha256(image.tobytes()).hexdigest()
    rgb = image.convert("RGB")
    try:
        return hashlib.sha256(rgb.tobytes()).hexdigest()
    finally:
        rgb.close()


def measurement(item, size):
    if not isinstance(item, dict):
        raise ValueError("Source observations must be dictionaries.")
    box = item.get("bbox")
    if not isinstance(box, list) or len(box) != 4 or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) for v in box
    ) or not (0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]):
        raise ValueError("Observed source measurement has an invalid original-image bbox.")
    label, score = item.get("detector_label"), item.get("detector_score")
    if not isinstance(label, str) or not label.strip() or isinstance(score, bool) or not isinstance(score, (int, float)) or not isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Observed source measurement needs a raw detector label and score.")
    return {key: deepcopy(item[key]) for key in MEASUREMENT_KEYS if key in item}


def reconstruct_args(config, output, workspace_root=ROOT):
    from run_objects import build_parser

    if not isinstance(config, dict) or config.get("detector") != "grounded":
        raise ValueError("Replay requires an original Grounding DINO configuration.")
    defaults = {action.dest: deepcopy(action.default) for action in build_parser()._actions if action.dest != "help"}
    defaults.update(deepcopy(config))
    for key in PATH_KEYS:
        if defaults.get(key) is None:
            raise ValueError(f"Source configuration is missing a local path: {key}")
        defaults[key] = Path(defaults[key]).expanduser().resolve()
    for key in ("video", "clip"):
        if defaults.get(key) is not None:
            if not isinstance(defaults[key], list):
                raise ValueError(f"Source {key} configuration must be a list.")
            defaults[key] = [Path(path).expanduser().resolve() for path in defaults[key]]
    workspace_root = Path(workspace_root).resolve()
    if defaults["sandbox_root"] != workspace_root:
        raise ValueError("This replay utility supports only sources from the current local sandbox.")
    defaults["sandbox_root"] = workspace_root
    defaults["output"] = Path(output).expanduser().resolve()
    return argparse.Namespace(**defaults)


def prepare_replay(source_run, output, workspace_root=ROOT, *, max_age=None):
    """Verify source artifacts and current source-image sequence before writing."""
    from object_pipeline.candidates import load_candidates, select_tracking_candidates
    from object_pipeline.pipeline import select_inputs
    from object_pipeline.sources import open_source

    root, source_run, output = (Path(value).expanduser().resolve() for value in (workspace_root, source_run, output))
    if source_run == root or not source_run.is_relative_to(root):
        raise ValueError("Source run must be inside the current sandbox.")
    if output.exists() or output == root or not output.is_relative_to(root) or output.is_relative_to(source_run):
        raise ValueError("Output must be a new sandbox subdirectory outside the read-only source run.")
    manifest_path, index_path = source_run / "run_manifest.json", source_run / "object_tracks.json"
    manifest, index = read_json(manifest_path), read_json(index_path)
    if manifest.get("status") != "completed" or index.get("status") != "completed":
        raise ValueError("Both source manifest and index must be completed.")
    upstream = manifest.get("detector", {})
    if "grounding dino" not in str(upstream.get("backend", "")).casefold() or upstream.get("fresh_detector_inference") is False:
        raise ValueError("Source must contain original Grounding DINO inference, not another replay.")
    clips = index.get("clips")
    if not isinstance(clips, list) or not clips or manifest.get("completed_source_count") != len(clips):
        raise ValueError("Completed source count does not agree with source clip records.")
    args = reconstruct_args(manifest.get("config"), output, root)
    overrides = {}
    if max_age is not None:
        if isinstance(max_age, bool) or not isinstance(max_age, int) or max_age < args.stride:
            raise ValueError("Replay max_age must be a positive integer >= source stride.")
        overrides["max_age"] = {"source":args.max_age, "replay":max_age}
        args.max_age = max_age
    selected = select_inputs(args)
    if [identifier for identifier, _ in selected] != [clip.get("video_id") for clip in clips]:
        raise ValueError("Source selection/order differs from the completed detector run.")
    old_ids = {item.get("concept_id", item.get("ID")) for item in index.get("object_order", [])}
    active = select_tracking_candidates(load_candidates(args.candidates), args.include_concept)
    if not {item["concept_id"] for item in active}.issubset(old_ids):
        raise ValueError("Replay cannot expand the source run's allowed Object set.")
    packets, hashes = [], {}
    for (video_id, image_path), clip in zip(selected, clips):
        frames_path = (source_run / clip["frames_file"]).resolve()
        if not frames_path.is_relative_to(source_run):
            raise ValueError("Source frame reference escapes its run directory.")
        source_path = Path(clip.get("source", {}).get("path", "")).expanduser().resolve()
        if source_path != image_path:
            raise ValueError("Configured image input differs from the source clip path.")
        frames = [json.loads(line) for line in frames_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if len(frames) != clip.get("frame_count"):
            raise ValueError("Source frame count differs from its completed index.")
        hashes[str(frames_path)] = digest(frames_path)
        previous = None
        with open_source(image_path, stride=args.stride, fps=args.fps, max_frames=args.max_frames) as image_source:
            loaded = iter(image_source)
            for frame in frames:
                try:
                    packet = next(loaded)
                except StopIteration as error:
                    raise ValueError("Current image source contains fewer frames than the recorded run.") from error
                try:
                    index_value = frame.get("frame_index")
                    if isinstance(index_value, bool) or not isinstance(index_value, int) or (previous is not None and index_value <= previous):
                        raise ValueError("Recorded frame indices must be strictly increasing integers.")
                    previous = index_value
                    if index_value != packet.frame_index or frame.get("image_size") != list(packet.image.size) or frame.get("frame_name") != packet.source_name:
                        raise ValueError("Current image frame index, name or dimensions differ from the recorded run.")
                    old_time = frame.get("timestamp_seconds")
                    new_time = packet.timestamp_seconds
                    if (old_time is None) != (new_time is None) or (old_time is not None and abs(old_time-new_time) > 1e-6):
                        raise ValueError("Current source timing differs from the recorded run.")
                    objects = frame.get("objects")
                    if not isinstance(objects, list):
                        raise ValueError("Source frame objects must be a list.")
                    raw = [measurement(item, packet.image.size) for item in objects if isinstance(item, dict) and item.get("valid") is True and item.get("state") == "observed"]
                    if any(item["detector_label"] == "person" for item in raw):
                        raise ValueError("Source Object observations must not contain person instances.")
                    subject = frame.get("subject", {})
                    if subject.get("valid") is True and subject.get("state") == "observed":
                        raw.append(measurement({"bbox":subject.get("bbox"), "detector_label":"person", "detector_score":subject.get("detector_score")}, packet.image.size))
                    packets.append({"video_id":video_id, "frame_index":packet.frame_index, "image_size":list(packet.image.size), "rgb_sha256":pixel_digest(packet.image), "measurements":raw})
                finally:
                    packet.image.close()
            try:
                extra = next(loaded)
            except StopIteration:
                pass
            else:
                extra.image.close()
                raise ValueError("Current image source contains more frames than the recorded run.")
    provenance = {
        "backend":"verified_detector_measurement_replay", "fresh_detector_inference":False,
        "source_run":str(source_run), "source_manifest_sha256":digest(manifest_path),
        "source_index_sha256":digest(index_path), "source_frames_sha256":hashes,
        "upstream_detector":deepcopy(upstream), "supported_detector_labels":deepcopy(upstream.get("supported_detector_labels", [])),
        "source_clip_ids":[clip["video_id"] for clip in clips], "expected_frame_count":len(packets),
        "retained_object_measurement_count":sum(item["detector_label"] != "person" for packet in packets for item in packet["measurements"]),
        "retained_selected_person_measurement_count":sum(item["detector_label"] == "person" for packet in packets for item in packet["measurements"]),
        "proposal_scope":"Only accepted observed source Object measurements; original rejected/raw proposals are unavailable.",
        "subject_scope":"Only the source's currently observed selected person is replayed; other raw person proposals are unavailable.",
        "recomputed_stages":["current image decode", "CLIP crop embeddings and verification", "subject/front filtering", "semantic NMS", "association and lifecycle"],
        "sequence_verification":"Source config/order, frame indices/names/timing/dimensions checked in preflight; RGB hashes checked again at detector call.",
        "image_integrity_limit":"Original run has no per-frame pixel hashes. Current source pixels are checked between preflight and replay, not retroactively against original inference pixels.",
        "replay_utility_sha256":digest(__file__), "consumed_frame_count":0, "replay_complete":False,
        "applied_config_overrides":overrides,
    }
    args.replay_source_run = str(source_run)
    args.fresh_detector_inference = False
    args.replay_config_overrides = overrides
    return args, VerifiedMeasurementReplay(packets, provenance)


class VerifiedMeasurementReplay:
    """Detector-compatible provider, enforcing a finite ordered image sequence."""
    def __init__(self, packets, provenance):
        self._packets = deepcopy(packets)
        self._metadata = deepcopy(provenance)
        self._position = 0
        self._open = False
        self._used = False

    def metadata(self):
        # The pipeline retains this metadata dictionary through context exit.
        return self._metadata

    def __enter__(self):
        if self._used:
            raise RuntimeError("Measurement replay is single-use.")
        self._open = self._used = True
        return self

    def detect(self, image):
        if not self._open or self._position >= len(self._packets):
            raise RuntimeError("Replay is closed or the pipeline requested more frames than recorded.")
        expected = self._packets[self._position]
        if list(image.size) != expected["image_size"] or pixel_digest(image) != expected["rgb_sha256"]:
            raise ValueError("Replay image dimensions/content/order differ from verified preflight.")
        self._position += 1
        self._metadata["consumed_frame_count"] = self._position
        return deepcopy(expected["measurements"])

    def __exit__(self, exc_type, exc_value, traceback):
        self._open = False
        self._metadata["replay_complete"] = exc_type is None and self._position == len(self._packets)
        if exc_type is None and self._position != len(self._packets):
            raise RuntimeError("Pipeline did not consume the complete recorded frame sequence.")


def run_replay(source_run, output, *, max_age=None, pipeline_runner=None, workspace_root=ROOT):
    args, provider = prepare_replay(source_run, output, workspace_root, max_age=max_age)
    deps = args.yolo_deps
    if deps.is_dir() and str(deps) not in sys.path:
        sys.path.insert(0, str(deps))
    if pipeline_runner is None:
        from object_pipeline.pipeline import run_pipeline
        pipeline_runner = run_pipeline
    def factory(*unused_args, **unused_kwargs):
        return provider
    return pipeline_runner(args, detector_factory=factory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-age", type=int, help="Optional current tracker age override, recorded separately from source config.")
    args = parser.parse_args(argv)
    try:
        result = run_replay(args.source_run, args.output, max_age=args.max_age)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError) as error:
        parser.exit(1, f"Verified measurement replay failed: {error}\n")
    print(f"Completed current-pipeline verification using recorded detector measurements (no fresh detector inference): {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
