"""Extract frozen clip features and fit a DANCE-style Object/Relation projection."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from vlm_concept_matcher import discover_clips, sample_frames


def read_matrix(path, key):
    data = torch.load(path, map_location="cpu", weights_only=True)
    ids = data["video_ids"]
    values = data[key]
    if not isinstance(ids, list) or not all(isinstance(item, str) and item for item in ids):
        raise ValueError(f"{path}: video_ids must be a list of nonempty strings.")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate video_ids.")
    if not torch.is_tensor(values) or values.ndim != 2 or values.shape[0] != len(ids):
        raise ValueError(f"{path}: {key} must have one row per video_id.")
    values = values.float()
    if not values.numel() or not torch.isfinite(values).all():
        raise ValueError(f"{path}: {key} must be a nonempty finite matrix.")
    return data, values


def save_artifact(path, payload, *inputs):
    path = path.expanduser().resolve()
    if any(path == input_path.expanduser().resolve() for input_path in inputs):
        raise ValueError(f"Output would overwrite an input: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as output:
            temporary_path = Path(output.name)
            torch.save(payload, output)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def select_device(name):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)


def extract(args):
    from PIL import Image
    from transformers import AutoProcessor, CLIPModel

    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    labels, _ = read_matrix(args.activations, "activations")
    dataset = args.dataset.expanduser().resolve()
    if not dataset.is_dir():
        raise ValueError(f"Dataset directory not found: {dataset}")
    clips = {clip["clip_id"]: clip["frames"] for clip in discover_clips(dataset)}
    video_ids = labels["video_ids"]
    missing = [video_id for video_id in video_ids if video_id not in clips]
    if missing:
        raise ValueError(f"{len(missing)} clips are missing in the dataset, for example {missing[:3]}.")

    frame_limit = args.max_frames_per_clip
    if frame_limit is None:
        frame_limit = labels.get("matching", {}).get("max_frames_per_clip", 16)
    device = select_device(args.device)
    model = CLIPModel.from_pretrained(args.model, local_files_only=args.local_files_only)
    model.to(device).eval().requires_grad_(False)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=args.local_files_only)
    features = []
    for clip_number, video_id in enumerate(video_ids, 1):
        paths = sample_frames(clips[video_id], frame_limit)
        batches = []
        for start in range(0, len(paths), args.batch_size):
            images = []
            for path in paths[start : start + args.batch_size]:
                try:
                    with Image.open(path) as opened:
                        images.append(opened.convert("RGB"))
                except (OSError, ValueError) as error:
                    print(f"[warning] {path}: {error}", file=sys.stderr)
            if images:
                inputs = processor(images=images, return_tensors="pt")
                with torch.inference_mode():
                    encoded = model.vision_model(pixel_values=inputs["pixel_values"].to(device))
                    batches.append(encoded.pooler_output.float().cpu())
        if not batches:
            raise ValueError(f"No readable frames for {video_id!r}.")
        features.append(torch.cat(batches).mean(dim=0))
        if clip_number % 25 == 0 or clip_number == len(video_ids):
            print(f"Extracted {clip_number}/{len(video_ids)} clips")

    matrix = torch.stack(features)
    if not torch.isfinite(matrix).all():
        raise ValueError("The frozen encoder returned non-finite features.")
    save_artifact(args.output, {
        "artifact_type": "clip_backbone_features",
        "schema_version": "1.0",
        "video_ids": video_ids,
        "features": matrix,
        "feature_config": {
            "model": args.model,
            "revision": getattr(model.config, "_commit_hash", None),
            "representation": "CLIP vision pooler output before visual projection",
            "pooling": "mean over sampled frames",
            "max_frames_per_clip": frame_limit,
        },
    }, args.activations)
    print(f"Saved frozen features {tuple(matrix.shape)} to {args.output}")


def split_rows(labels, split_path, validation_fraction, seed):
    ids = labels["video_ids"]
    row_by_id = {video_id: row for row, video_id in enumerate(ids)}
    if split_path is not None:
        split = json.loads(split_path.read_text(encoding="utf-8-sig"))
        train_ids, val_ids = split["train"], split["validation"]
        selected = train_ids + val_ids
        if len(set(selected)) != len(selected) or any(video_id not in row_by_id for video_id in selected):
            raise ValueError("Split contains duplicate, overlapping or unknown video_ids.")
        train_rows = [row_by_id[video_id] for video_id in train_ids]
        val_rows = [row_by_id[video_id] for video_id in val_ids]
    else:
        if not 0 < validation_fraction < 1:
            raise ValueError("--validation-fraction must be between 0 and 1.")
        rng = random.Random(seed)
        groups = defaultdict(list)
        actions = labels.get("action_folders", [None] * len(ids))
        if len(actions) != len(ids):
            raise ValueError("action_folders must have one entry per clip.")
        for row, action in enumerate(actions):
            groups[action].append(row)
        train_rows, val_rows = [], []
        for group in groups.values():
            rng.shuffle(group)
            count = min(len(group) - 1, max(1, round(len(group) * validation_fraction))) if len(group) > 1 else 0
            val_rows.extend(group[:count])
            train_rows.extend(group[count:])
    if min(len(train_rows), len(val_rows)) < 3:
        raise ValueError("Use at least three clips in both train and validation (or provide --split-json).")
    return train_rows, val_rows


def cubed_columns(values):
    centered = values - values.mean(dim=0, keepdim=True)
    # Rescaling before cubing preserves cosine and avoids very small/large norms.
    scale = centered.detach().abs().amax(dim=0, keepdim=True).clamp_min(1e-12)
    return (centered / scale).pow(3)


def concept_similarity(predictions, targets):
    return F.cosine_similarity(cubed_columns(predictions), targets, dim=0, eps=1e-8)


def train(args):
    if args.steps < 1 or args.eval_every < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Steps, evaluation interval and learning rate must be positive.")
    labels, targets = read_matrix(args.activations, "activations")
    backbone, features = read_matrix(args.features, "features")
    order = labels["concept_order"]
    if len(order) != targets.shape[1] or len({item["concept_id"] for item in order}) != len(order):
        raise ValueError("concept_order must give a unique ID for each activation column.")
    if any(item["category"] not in {"Object", "Relation"} for item in order):
        raise ValueError("This trainer expects only Object and Relation concept columns.")

    feature_rows = {video_id: row for row, video_id in enumerate(backbone["video_ids"])}
    missing = [video_id for video_id in labels["video_ids"] if video_id not in feature_rows]
    if missing:
        raise ValueError(f"Missing backbone features for {len(missing)} clips, for example {missing[:3]}.")
    features = features[[feature_rows[video_id] for video_id in labels["video_ids"]]]
    train_rows, val_rows = split_rows(labels, args.split_json, args.validation_fraction, args.seed)
    device = select_device(args.device)
    x_train, x_val = features[train_rows].to(device), features[val_rows].to(device)
    y_train, y_val = targets[train_rows].to(device), targets[val_rows].to(device)
    train_mask = y_train.amax(dim=0) - y_train.amin(dim=0) > 1e-7
    val_mask = train_mask & (y_val.amax(dim=0) - y_val.amin(dim=0) > 1e-7)
    if not val_mask.any():
        raise ValueError("No concept has varying targets in both train and validation.")
    y_train_cubed = cubed_columns(y_train[:, train_mask])
    y_val_cubed = cubed_columns(y_val[:, val_mask])

    torch.manual_seed(args.seed)
    layer = torch.nn.Linear(features.shape[1], targets.shape[1], bias=False).to(device)
    with torch.no_grad():
        # Constant target columns have no cosine supervision.
        layer.weight[~train_mask] = 0
    optimizer = torch.optim.Adam(layer.parameters(), lr=args.learning_rate)

    @torch.no_grad()
    def validate():
        similarities = concept_similarity(layer(x_val)[:, val_mask], y_val_cubed)
        score = float(similarities.mean())
        if not math.isfinite(score):
            raise ValueError("Non-finite validation similarity.")
        return score, similarities.cpu()

    initial_score, _ = validate()
    best_score = -math.inf
    best_step = 0
    best_weights = None
    print(f"Train clips: {len(train_rows)}; validation clips: {len(val_rows)}; initial cosine: {initial_score:.4f}")
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = -concept_similarity(layer(x_train)[:, train_mask], y_train_cubed).mean()
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite training loss at step {step}.")
        loss.backward()
        optimizer.step()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            score, _ = validate()
            if score > best_score:
                best_score, best_step = score, step
                best_weights = layer.weight.detach().cpu().clone()
            print(f"Step {step:4d} | train cosine {-float(loss.detach()):.4f} | validation cosine {score:.4f}")

    layer.load_state_dict({"weight": best_weights})
    _, per_concept = validate()
    train_activations = layer(x_train).detach().cpu()
    per_column = [None] * len(order)
    for index, score in zip(val_mask.nonzero(as_tuple=True)[0].tolist(), per_concept.tolist()):
        per_column[index] = score
    input_paths = [args.activations, args.features]
    if args.split_json is not None:
        input_paths.append(args.split_json)
    save_artifact(args.output, {
        "artifact_type": "trained_concept_layer",
        "schema_version": "1.0",
        "state_dict": {"weight": best_weights},
        "input_dim": features.shape[1],
        "concept_order": order,
        "train_activation_mean": train_activations.mean(dim=0),
        "train_activation_std": train_activations.std(dim=0, unbiased=False),
        "trainable_concepts": train_mask.cpu(),
        "feature_config": backbone.get("feature_config", {}),
        "teacher_model": labels.get("model", {}),
        "teacher_matching": labels.get("matching", {}),
        "split": {
            "train": [labels["video_ids"][row] for row in train_rows],
            "validation": [labels["video_ids"][row] for row in val_rows],
            "seed": args.seed,
        },
        "metrics": {
            "loss": "centered cosine cubed over clips per concept",
            "initial_validation_cosine": initial_score,
            "best_validation_cosine": best_score,
            "best_step": best_step,
            "validation_cosine_by_concept": per_column,
        },
    }, *input_paths)
    print(f"Saved trained weights {tuple(best_weights.shape)} from step {best_step} to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    extract_parser = subcommands.add_parser("extract", help="Extract frozen visual features from clip frames.")
    extract_parser.add_argument("--dataset", type=Path, required=True)
    extract_parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    extract_parser.add_argument("--local-files-only", action="store_true")
    extract_parser.add_argument("--max-frames-per-clip", type=int)
    extract_parser.add_argument("--batch-size", type=int, default=16)
    extract_parser.set_defaults(handler=extract)

    train_parser = subcommands.add_parser("train", help="Fit a linear layer from features to VLM scores.")
    train_parser.add_argument("--features", type=Path, required=True)
    train_parser.add_argument("--split-json", type=Path)
    train_parser.add_argument("--validation-fraction", type=float, default=0.33)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--steps", type=int, default=500)
    train_parser.add_argument("--eval-every", type=int, default=50)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.set_defaults(handler=train)
    for command in (extract_parser, train_parser):
        command.add_argument("--activations", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", default="auto")
    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
