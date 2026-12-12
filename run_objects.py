"""Detect, visually match, and track objects in RGB videos or numbered RGB frames."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

from object_pipeline.pipeline import run_pipeline


ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parents[1]
ASSETS = ROOT.parent / "LLM_Relation_BodyPart"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--video", type=Path, action="append", help="RGB video file; repeat for multiple videos.")
    inputs.add_argument("--clip", type=Path, action="append", help="Numbered RGB frame folder; repeat for multiple clips.")
    inputs.add_argument("--video-id", action="append", help="Relative frame-folder ID under --dataset; repeat to select clips.")
    inputs.add_argument("--all-clips", action="store_true", help="Discover every numbered frame folder under --dataset.")
    parser.add_argument("--dataset", type=Path, default=RESEARCH / "Dataset" / "EduAction_img")
    parser.add_argument("--output", type=Path, required=True, help="New run directory inside this sandbox.")
    parser.add_argument("--candidates", type=Path, default=ROOT / "Concepts" / "object_candidates.json")
    parser.add_argument("--detector", choices=("grounded", "yolo", "efficientdet"), default="grounded",
                        help="Grounding DINO text-conditioned detection; alternatives remain available for comparison.")
    parser.add_argument("--object-model", type=Path, help="Existing local model directory, .pt, or .tflite checkpoint.")
    parser.add_argument("--vision-deps", "--yolo-deps", dest="yolo_deps", type=Path, default=ROOT / ".deps_yolo",
                        help="Optional isolated vision-library directory; otherwise use the installed environment.")
    parser.add_argument("--detector-imgsz", type=int, default=640)
    parser.add_argument("--detector-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--mediapipe-deps", type=Path, default=ASSETS / ".deps")
    parser.add_argument("--clip-model", type=Path, default=RESEARCH / "Models" / "clip-vit-base-patch32")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--scope", choices=("vocabulary",), default="vocabulary",
                        help="Only important, accepted Object concepts are tracked.")
    parser.add_argument("--include-concept", action="append", help="Restrict important Object concepts by name or ID; repeat.")
    parser.add_argument("--subject-box", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                        help="Optional fixed target-person bbox in normalized 0..1 coordinates.")
    parser.add_argument("--front-overlap", type=float, default=0.5,
                        help="Minimum object-box fraction inside target's 2D front workspace.")
    parser.add_argument("--detection-threshold", type=float, default=0.2,
                        help="Proposal score cutoff; Object verification still applies before tracking.")
    parser.add_argument("--nms-iou", type=float, default=0.4)
    parser.add_argument("--verified-nms-iou", type=float, default=0.35,
                        help="Suppress overlapping proposals after they resolve to the same Object concept.")
    parser.add_argument("--tile-size", type=int, default=0, help="Optional square detector views in original pixels; 0 disables.")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, help="Limit sampled frames per source (smoke/debug only).")
    parser.add_argument("--fps", type=float, help="Known original FPS for image folders, or explicit video FPS override.")
    parser.add_argument("--max-age", type=int, default=12, help="Maximum missed gap in ORIGINAL frame indices; 12 = 0.48s at 25FPS.")
    parser.add_argument("--min-iou", type=float, default=0.1)
    parser.add_argument("--max-center-distance", type=float, default=1.0)
    parser.add_argument("--max-appearance-distance", type=float, default=0.4)
    parser.add_argument("--min-clip-similarity", type=float, default=0.2, help="Required concept-match cosine cutoff (uncalibrated).")
    parser.add_argument("--min-clip-margin", type=float, default=0.0, help="Optional minimum gap to runner-up compatible concept.")
    parser.add_argument("--min-global-margin", type=float, default=-0.02,
                        help="Required mapped-concept gap to all other concepts; -.02 tolerates close visual ties.")
    parser.add_argument("--preview", action="store_true", help="Save up to six annotated RGB frames per source as a contact sheet.")
    parser.add_argument("--annotated-video", action="store_true", help="Save sampled frames as an annotated MP4; known FPS required.")
    return parser


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    args.sandbox_root = ROOT
    if args.object_model is None:
        args.object_model = {
            "grounded": ROOT / "Models" / "grounding-dino-tiny",
            "yolo": ROOT / "Models" / "yolo26s.pt",
            "efficientdet": ASSETS / "Models" / "efficientdet_lite2.tflite",
        }[args.detector]
    for name in ("dataset", "output", "candidates", "object_model", "mediapipe_deps", "yolo_deps", "clip_model"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.output == ROOT or not args.output.is_relative_to(ROOT) or args.output.exists():
        parser.error("Use a NEW output subdirectory inside VLM_RelationNew.")
    if min(args.threads, args.batch_size, args.stride, args.max_age) < 1 or args.tile_size < 0:
        parser.error("Threads, batch size, stride and max-age must be positive; tile-size must be nonnegative.")
    if args.max_age < args.stride:
        parser.error("--max-age uses ORIGINAL frame gaps and must be >= --stride to preserve IDs between samples.")
    if args.detector_imgsz < 32 or args.detector_imgsz % 32:
        parser.error("--detector-imgsz must be a positive multiple of 32, at least 32.")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive.")
    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
        parser.error("--fps must be finite and positive.")
    for name in ("detection_threshold", "nms_iou", "verified_nms_iou", "min_iou", "front_overlap"):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 < value <= 1:
            parser.error(f"--{name.replace('_', '-')} must be in (0, 1].")
    if (not math.isfinite(args.max_center_distance) or args.max_center_distance <= 0
            or not math.isfinite(args.max_appearance_distance) or not 0 <= args.max_appearance_distance <= 2
            or not math.isfinite(args.min_clip_margin) or not 0 <= args.min_clip_margin <= 2
            or not math.isfinite(args.min_global_margin) or not -1 <= args.min_global_margin <= 2):
        parser.error("Invalid tracking distance or CLIP margin.")
    if not math.isfinite(args.min_clip_similarity) or not 0 <= args.min_clip_similarity <= 1:
        parser.error("--min-clip-similarity must be in [0, 1].")
    if args.subject_box is not None:
        x1, y1, x2, y2 = args.subject_box
        if not all(math.isfinite(value) for value in args.subject_box) or not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            parser.error("--subject-box must be a positive normalized xyxy box inside [0, 1].")
    try:
        result = run_pipeline(args)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Object pipeline failed: {error}\n")
    print(f"Completed: {result}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
