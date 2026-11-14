"""Predict Object and Relation scores from VideoMAE clip embeddings."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

from train_concept_layer import read_matrix


def main():
    results = Path(__file__).resolve().parents[1] / "Results" / "concepts_31"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=results / "concept_model.pt")
    parser.add_argument("--features", type=Path, default=results / "backbone_features.pt")
    parser.add_argument("--split-json", type=Path, default=results / "split.json")
    parser.add_argument("--vlm-report", type=Path, default=results / "vlm_report.json")
    parser.add_argument("--output", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--video-id", help="Predict one clip. By default, predict the holdout.")
    selection.add_argument("--stage3-export", action="store_true",
                           help="Export sigmoid concept scores and action labels for train, validation and test.")
    args = parser.parse_args()

    split_path = args.split_json
    label_path = args.vlm_report
    default_name = "stage3_concept_predictions.json" if args.stage3_export else "concept_predictions.json"
    output = (args.output or args.checkpoint.parent / default_name).expanduser().resolve()
    inputs = [args.checkpoint, args.features, split_path, label_path]
    if output.suffix.lower() != ".json" or output in {path.expanduser().resolve() for path in inputs}:
        parser.error("--output must be a separate .json file.")
    try:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint.get("artifact_type") != "trained_concept_layer":
            raise ValueError("Expected a trained concept layer checkpoint.")
        backbone, features = read_matrix(args.features, "features")
        expected_model = checkpoint["feature_config"].get("model")
        actual_model = backbone.get("feature_config", {}).get("model")
        if expected_model and actual_model and expected_model != actual_model:
            raise ValueError(f"Expected {expected_model} features, received {actual_model}.")

        order = checkpoint["concept_order"]
        weight = checkpoint["state_dict"]["weight"]
        input_dim = checkpoint["input_dim"]
        if weight.shape != (len(order), input_dim) or features.shape[1] != input_dim:
            raise ValueError("Embedding size or concept order does not match the checkpoint.")

        row_metadata = {}
        if args.video_id:
            video_ids = [args.video_id]
            selected = "single_clip"
        else:
            split = json.loads(split_path.read_text(encoding="utf-8"))
            fitted_ids = set(checkpoint["split"]["train"] + checkpoint["split"]["validation"])
            if fitted_ids.intersection(split["test"]):
                raise ValueError("The holdout overlaps clips used to fit or select this checkpoint.")
            if args.stage3_export:
                for name in ("train", "validation"):
                    if set(split[name]) != set(checkpoint["split"][name]):
                        raise ValueError(f"The {name} split does not match the checkpoint.")
                groups = ("train", "validation", "test")
                video_ids = [video_id for name in groups for video_id in split[name]]
                label_rows = json.loads(label_path.read_text(encoding="utf-8"))["clip_results"]
                actions = {row["video_id"]: row["action_folder"] for row in label_rows}
                if len(actions) != len(label_rows):
                    raise ValueError("Duplicate video_ids in the action label source.")
                for name in groups:
                    for video_id in split[name]:
                        label = actions.get(video_id)
                        if not isinstance(label, str) or not label.strip():
                            raise ValueError(f"Missing action label for {video_id!r}.")
                        row_metadata[video_id] = {"split": name, "action_label": label}
                selected = "train_validation_test"
            else:
                video_ids = split["test"]
                selected = "holdout"
        row_by_id = {video_id: row for row, video_id in enumerate(backbone["video_ids"])}
        missing = [video_id for video_id in video_ids if video_id not in row_by_id]
        if missing:
            raise ValueError(f"Missing embeddings for {len(missing)} clip(s): {missing[:3]}")
        if not video_ids or len(set(video_ids)) != len(video_ids):
            raise ValueError("Prediction IDs must be nonempty and unique.")

        with torch.inference_mode():
            scores = F.linear(features[[row_by_id[video_id] for video_id in video_ids]], weight)
            sigmoid_scores = scores.sigmoid()
        if not torch.isfinite(scores).all():
            raise ValueError("The concept layer returned non-finite scores.")
        raw_score_type = "raw_concept_activation"
        sigmoid_score_type = "independent_uncalibrated_concept_score"
        if args.stage3_export:
            primary_scores, auxiliary_scores = sigmoid_scores, scores
            primary_type, auxiliary_type = sigmoid_score_type, raw_score_type
            auxiliary_key, auxiliary_type_key = "raw_scores", "raw_score_type"
        else:
            primary_scores, auxiliary_scores = scores, sigmoid_scores
            primary_type, auxiliary_type = raw_score_type, sigmoid_score_type
            auxiliary_key, auxiliary_type_key = "sigmoid_scores", "sigmoid_score_type"
        concept_ids = [column["concept_id"] for column in order]
        report = {
            "artifact_type": "concept_predictions",
            "checkpoint": args.checkpoint.name,
            "selection": selected,
            "score_type": primary_type,
            auxiliary_type_key: auxiliary_type,
            "concept_order": order,
            "predictions": [
                {
                    "video_id": video_id,
                    **row_metadata.get(video_id, {}),
                    "scores": dict(zip(concept_ids, values, strict=True)),
                    auxiliary_key: dict(zip(concept_ids, auxiliary_values, strict=True)),
                }
                for video_id, values, auxiliary_values in zip(
                    video_ids, primary_scores.tolist(), auxiliary_scores.tolist(), strict=True
                )
            ],
        }
        if args.stage3_export:
            report["split_counts"] = {name: len(split[name]) for name in groups}
            report["classifier_input"] = "scores in concept_order"
            report["classifier_target"] = "action_label"
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=output.parent, suffix=".tmp", delete=False,
            ) as destination:
                temporary = Path(destination.name)
                json.dump(report, destination, indent=2, ensure_ascii=False, allow_nan=False)
                destination.write("\n")
            temporary.replace(output)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")
    print(f"Saved {scores.shape[0]} clips x {scores.shape[1]} concept scores to {output}")


if __name__ == "__main__":
    main()
