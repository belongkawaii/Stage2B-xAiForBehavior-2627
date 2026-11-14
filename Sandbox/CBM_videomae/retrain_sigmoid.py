"""Retrain the Concept Layer using sigmoid-transformed CLIP targets."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from train_concept_layer import concept_similarity, cubed_columns, read_matrix, save_artifact


def heldout_agreement(checkpoint_path, split, teacher, targets, backbone, features):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["concept_order"] != teacher["concept_order"]:
        raise ValueError("Checkpoint and teacher concept order differ.")
    if any(checkpoint["split"][name] != split[name] for name in ("train", "validation")):
        raise ValueError("The checkpoint uses a different split.")
    if checkpoint["feature_config"] != backbone["feature_config"]:
        raise ValueError("The checkpoint uses different backbone features.")
    feature_rows = {video_id: row for row, video_id in enumerate(backbone["video_ids"])}
    target_rows = {video_id: row for row, video_id in enumerate(teacher["video_ids"])}
    test_ids = split["test"]
    x = features[[feature_rows[video_id] for video_id in test_ids]]
    y = targets[[target_rows[video_id] for video_id in test_ids]]
    mask = y.amax(dim=0) - y.amin(dim=0) > 1e-7
    if not mask.any() or not checkpoint["trainable_concepts"][mask].all():
        raise ValueError("Both checkpoints must predict the same varying concept columns.")
    with torch.inference_mode():
        prediction = F.linear(x, checkpoint["state_dict"]["weight"])
        values = concept_similarity(prediction[:, mask], cubed_columns(y[:, mask]))
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite holdout agreement.")
    return {
        "selected_step": checkpoint["metrics"]["best_step"],
        "heldout_cosine_cubed_vs_raw_clip": float(values.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    sandbox = Path(__file__).resolve().parent
    results = sandbox / "Results"
    output = results / "sigmoid_teacher"
    raw_path = results / "vlm_activations.pt"
    features_path = results / "backbone_features.pt"
    split_path = results / "split.json"
    baseline_path = results / "concept_model.pt"
    sigmoid_path = output / "vlm_activations_sigmoid.pt"
    model_path = output / "concept_model.pt"
    stage3_path = output / "stage3_concept_predictions.json"

    teacher, raw_targets = read_matrix(raw_path, "activations")
    backbone, features = read_matrix(features_path, "features")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    all_ids = split["train"] + split["validation"] + split["test"]
    if len(set(all_ids)) != len(all_ids) or set(all_ids) != set(teacher["video_ids"]):
        raise ValueError("Expected disjoint splits covering the VLM labels.")
    baseline = heldout_agreement(baseline_path, split, teacher, raw_targets, backbone, features)
    sigmoid_targets = raw_targets.sigmoid()
    save_artifact(sigmoid_path, {
        **teacher,
        "activations": sigmoid_targets,
        "matching": {**teacher["matching"], "target_activation": "sigmoid"},
        "source_activations": raw_path.name,
    }, raw_path)
    print(f"Saved sigmoid targets: {tuple(sigmoid_targets.shape)} to {sigmoid_path}", flush=True)

    scripts = sandbox.parents[1] / "Scripts"
    subprocess.run([
        sys.executable, "-B", "-u", str(scripts / "train_concept_layer.py"), "train",
        "--activations", str(sigmoid_path), "--features", str(features_path),
        "--split-json", str(split_path), "--output", str(model_path),
        "--device", "cpu", "--steps", "500", "--eval-every", "50", "--seed", "42",
    ], check=True)
    subprocess.run([
        sys.executable, "-B", "-u", str(sandbox / "predict_concepts.py"),
        "--checkpoint", str(model_path), "--stage3-export", "--output", str(stage3_path),
    ], check=True)
    retrained = heldout_agreement(model_path, split, teacher, raw_targets, backbone, features)
    summary = {
        "split_counts": {name: len(ids) for name, ids in split.items()},
        "target_activation": "sigmoid",
        "sigmoid_target_range": [float(sigmoid_targets.min()), float(sigmoid_targets.max())],
        "baseline": baseline,
        "sigmoid_teacher": retrained,
        "metric_scope": "Both checkpoints compared with the same original CLIP targets on the same holdout.",
    }
    (output / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
