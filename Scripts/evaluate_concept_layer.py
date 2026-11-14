"""Measure held-out agreement between the concept layer and CLIP soft labels."""

import argparse
import json
import sys
from pathlib import Path

import torch

from train_concept_layer import concept_similarity, cubed_columns, read_matrix


def main():
    root = Path(__file__).resolve().parents[1] / "Results" / "concepts_31"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=root / "concept_model.pt")
    parser.add_argument("--split-json", type=Path, default=root / "split.json")
    parser.add_argument("--activations", type=Path, default=root / "vlm_activations_sigmoid.pt")
    parser.add_argument("--features", type=Path, default=root / "backbone_features.pt")
    parser.add_argument("--output", type=Path, default=root / "metrics.json")
    args = parser.parse_args()
    sources = (args.checkpoint, args.split_json, args.activations, args.features)
    if args.output.resolve() in {source.resolve() for source in sources}:
        parser.error("--output must differ from all input files.")

    model = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    split = json.loads(args.split_json.read_text(encoding="utf-8-sig"))
    targets, soft_labels = read_matrix(args.activations, "activations")
    backbone, features = read_matrix(args.features, "features")
    ids = targets["video_ids"]
    all_ids = split["train"] + split["validation"] + split["test"]
    if len(set(all_ids)) != len(all_ids) or set(all_ids) != set(ids):
        raise ValueError("Expected disjoint splits covering the clips with soft labels.")
    if any(model["split"][name] != split[name] for name in ("train", "validation")):
        raise ValueError("The checkpoint was trained with a different split.")
    if model["concept_order"] != targets["concept_order"]:
        raise ValueError("Model and soft label columns differ.")

    x_rows = {video_id: row for row, video_id in enumerate(backbone["video_ids"])}
    y_rows = {video_id: row for row, video_id in enumerate(ids)}
    test_ids = split["test"]
    x_test = features[[x_rows[video_id] for video_id in test_ids]]
    y_test = soft_labels[[y_rows[video_id] for video_id in test_ids]]
    layer = torch.nn.Linear(model["input_dim"], len(model["concept_order"]), bias=False)
    layer.load_state_dict(model["state_dict"])
    with torch.inference_mode():
        predictions = layer(x_test)
    if predictions.shape != y_test.shape or not torch.isfinite(predictions).all():
        raise ValueError("Invalid outputs from the loaded checkpoint.")
    mask = model["trainable_concepts"] & (y_test.amax(dim=0) - y_test.amin(dim=0) > 1e-7)
    if not mask.any():
        raise ValueError("No trained concepts have varying held-out scores.")
    scores = concept_similarity(predictions[:, mask], cubed_columns(y_test[:, mask]))
    columns = [
        {**model["concept_order"][position], "test_cosine_cubed": score}
        for position, score in zip(mask.nonzero(as_tuple=True)[0].tolist(), scores.tolist(), strict=True)
    ]
    metrics = {
        "test_clips": len(test_ids),
        "concept_count": predictions.shape[1],
        "concepts_evaluated": len(columns),
        "best_step": model["metrics"]["best_step"],
        "initial_validation_cosine": model["metrics"]["initial_validation_cosine"],
        "best_validation_cosine": model["metrics"]["best_validation_cosine"],
        "test_cosine_cubed": float(scores.mean()),
        "test_by_category": {
            category: sum(values) / len(values)
            for category in ("Object", "Relation")
            if (values := [item["test_cosine_cubed"] for item in columns if item["category"] == category])
        },
        "test_by_concept": columns,
        "target_activation": targets.get("matching", {}).get("target_activation", "raw"),
        "metric_scope": "Agreement with VLM soft labels on the test clips in the supplied split.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "test_by_concept"}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        sys.exit(f"Error: {error}")
