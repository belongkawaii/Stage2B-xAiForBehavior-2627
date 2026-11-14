"""Prepare VideoMAE features, score concepts, train the concept layer and export predictions."""

import argparse
import subprocess
import sys
from pathlib import Path

from train_concept_layer import read_matrix, save_artifact


def main():
    scripts = Path(__file__).resolve().parent
    project = scripts.parent
    local_model = project / "Models" / "clip-vit-base-patch32"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=project / "Dataset" / "EduAction_img")
    parser.add_argument("--embeddings-dir", type=Path, help="Directory with the original train, val and test PT/CSV pairs.")
    parser.add_argument("--metadata", type=Path, help="PyTorch metadata to use in single-source mode.")
    parser.add_argument("--index", type=Path, help="CSV to use in single-source mode.")
    parser.add_argument("--candidates", type=Path, default=project / "Concepts" / "classroom_candidates.json")
    parser.add_argument("--output-dir", type=Path, default=project / "Results" / "concepts_31")
    parser.add_argument("--model", default=str(local_model) if local_model.is_dir() else "openai/clip-vit-base-patch32")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.embeddings_dir is not None and (args.metadata is not None or args.index is not None):
        parser.error("--embeddings-dir cannot be combined with --metadata or --index.")
    if args.metadata is not None or args.index is not None:
        embeddings = [
            "--metadata", args.metadata or project / "Embeddings" / "eduaction_train_with_metadata.pt",
            "--index", args.index or project / "Embeddings" / "eduaction_train_index.csv",
        ]
    else:
        embeddings = ["--embeddings-dir", args.embeddings_dir or project / "Embeddings"]
    output = args.output_dir.expanduser().resolve()

    def run(script, *arguments):
        subprocess.run([sys.executable, "-B", "-u", str(scripts / script), *map(str, arguments)], check=True)

    raw_path = output / "vlm_activations.pt"
    sigmoid_path = output / "vlm_activations_sigmoid.pt"
    features_path = output / "backbone_features.pt"
    split_path = output / "split.json"
    report_path = output / "vlm_report.json"
    model_path = output / "concept_model.pt"
    prediction_path = output / "stage3_concept_predictions.json"

    try:
        run("prepare_videomae_data.py", "--dataset", args.dataset, "--output-dir", output, *embeddings)
        offline = ["--local-files-only"] if args.local_files_only else []
        run("vlm_concept_matcher.py",
            "--dataset", args.dataset, "--candidates", args.candidates, "--clip-split-json", split_path,
            "--output", report_path, "--training-output", raw_path, "--model", args.model, "--device", args.device,
            "--max-frames-per-clip", "4", "--aggregation", "topk", "--topk-fraction", "0.2", *offline)
        teacher, activations = read_matrix(raw_path, "activations")
        save_artifact(sigmoid_path, {
            **teacher,
            "activations": activations.sigmoid(),
            "matching": {**teacher["matching"], "target_activation": "sigmoid"},
            "source_activations": raw_path.name,
        }, raw_path)
        print(f"Saved sigmoid targets to {sigmoid_path}", flush=True)

        common = ["--features", features_path, "--split-json", split_path]
        run("train_concept_layer.py", "train", *common,
            "--activations", sigmoid_path, "--output", model_path,
            "--device", args.device, "--steps", "500", "--eval-every", "50", "--seed", "42")
        run("evaluate_concept_layer.py", *common,
            "--checkpoint", model_path, "--activations", sigmoid_path, "--output", output / "metrics.json")
        run("predict_concepts.py", *common,
            "--checkpoint", model_path, "--vlm-report", report_path, "--stage3-export", "--output", prediction_path)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
