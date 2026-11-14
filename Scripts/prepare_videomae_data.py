"""Match precomputed VideoMAE embeddings to frame folders and prepare clip splits."""

import argparse
import csv
import json
import random
import tempfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import torch

from train_concept_layer import save_artifact
from vlm_concept_matcher import discover_clips


def write_json(path, contents):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(contents, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_embedding_rows(metadata, index_path):
    source = torch.load(metadata, map_location="cpu", weights_only=True)
    features = source["features"]
    with index_path.open(encoding="utf-8-sig", newline="") as stream:
        index = list(csv.DictReader(stream))
    if (
        not torch.is_tensor(features)
        or features.ndim != 2
        or not features.numel()
        or len(features) != len(index)
        or not torch.isfinite(features).all()
        or [row["relative_path"] for row in index] != source["relative_paths"]
        or [int(row["sample_id"]) for row in index] != source["sample_ids"].tolist()
        or [int(row["label_id"]) for row in index] != source["labels"].tolist()
    ):
        raise ValueError(f"{index_path} and {metadata} must describe the same rows in the same order.")

    paths = [PurePosixPath(row["relative_path"].replace("\\", "/")) for row in index]
    video_ids = [path.with_suffix("").as_posix() for path in paths]
    if len(set(video_ids)) != len(video_ids):
        raise ValueError("Duplicate video IDs after removing video extensions.")
    return source, video_ids, [row["label"] for row in index]

def stratified_split(groups, seed):
    rng = random.Random(seed)
    split = {"train": [], "validation": [], "test": []}
    for action, group in sorted(groups.items()):
        rng.shuffle(group)
        holdout = max(1, round(0.15 * len(group)))
        if len(group) <= 2 * holdout:
            raise ValueError(f"Not enough matching clips to split {action!r}.")
        split["validation"].extend(group[:holdout])
        split["test"].extend(group[holdout : 2 * holdout])
        split["train"].extend(group[2 * holdout :])
    return split


def prepare_data(args):
    dataset = args.dataset.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    features_path = output_dir / "backbone_features.pt"
    split_path = output_dir / "split.json"
    summary_path = output_dir / "data_summary.json"
    if not dataset.is_dir():
        raise ValueError(f"Dataset directory not found: {dataset}")
    if args.embeddings_dir is None:
        sources = [(None, args.metadata.expanduser().resolve(), args.index.expanduser().resolve())]
    else:
        root = args.embeddings_dir.expanduser().resolve()
        sources = [
            (name, root / f"eduaction_{stem}_with_metadata.pt", root / f"eduaction_{stem}_index.csv")
            for name, stem in (("train", "train"), ("validation", "val"), ("test", "test"))
        ]
    inputs = [path.resolve() for _, metadata, index_path in sources for path in (metadata, index_path)]
    for path in (features_path, split_path, summary_path):
        if path.resolve() in inputs:
            raise ValueError(f"Output would overwrite an input: {path}")
        if path.is_dir():
            raise ValueError(f"Output must point to a file: {path}")

    clips = {clip["clip_id"]: clip for clip in discover_clips(dataset)}
    split = {}
    groups = defaultdict(list)
    seen_ids = set()
    missing_ids = []
    matched_ids = []
    feature_parts = []
    feature_signature = None
    for name, metadata, index_path in sources:
        source, video_ids, actions = load_embedding_rows(metadata, index_path)
        features = source["features"]
        signature = (source["model"], source["fold"], features.shape[1], features.dtype)
        if feature_signature is not None and signature != feature_signature:
            raise ValueError(f"Incompatible VideoMAE embeddings in {metadata}.")
        feature_signature = signature
        if overlap := seen_ids.intersection(video_ids):
            raise ValueError(f"The supplied splits share video IDs: {sorted(overlap)[:3]}")
        seen_ids.update(video_ids)

        matched = []
        for row, (video_id, action) in enumerate(zip(video_ids, actions, strict=True)):
            if video_id not in clips:
                missing_ids.append(video_id)
                continue
            if action != clips[video_id]["action_folder"]:
                raise ValueError(f"Action metadata differs for {video_id!r}.")
            groups[action].append(video_id)
            matched.append(row)
        matched_in_source = [video_ids[row] for row in matched]
        if name is not None:
            split[name] = matched_in_source
        matched_ids.extend(matched_in_source)
        feature_parts.append(features[matched])

    if args.embeddings_dir is not None and missing_ids:
        raise ValueError(f"Missing frame folders for {len(missing_ids)} embedding IDs: {missing_ids[:3]}")
    if not matched_ids:
        raise ValueError("No embedding IDs match the clip folders in the dataset.")
    seed = None
    if args.embeddings_dir is None:
        seed = 42
        split = stratified_split(groups, seed)

    summary = {
        "dataset": str(dataset),
        "embedding_rows": len(seen_ids),
        "matched_clips": len(matched_ids),
        "missing_video_ids": missing_ids,
        "matched_by_action": {action: len(group) for action, group in sorted(groups.items())},
        "split_sizes": {name: len(ids) for name, ids in split.items()},
        "seed": seed,
    }
    save_artifact(features_path, {
        "artifact_type": "clip_backbone_features",
        "features": torch.cat(feature_parts),
        "video_ids": matched_ids,
        "feature_config": {
            "model": feature_signature[0],
            "source_fold": feature_signature[1],
            "provenance": "User-provided embeddings",
        },
    }, *inputs)
    write_json(split_path, split)
    write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Root directory of the original clip frames.")
    parser.add_argument("--embeddings-dir", type=Path, help="Directory with EduAction train, val and test PT/CSV pairs.")
    parser.add_argument("--metadata", type=Path, help="PyTorch metadata for a single source to split internally.")
    parser.add_argument("--index", type=Path, help="CSV describing the rows of --metadata.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the prepared feature and split files.")
    args = parser.parse_args()
    if args.embeddings_dir is None and (args.metadata is None or args.index is None):
        parser.error("Supply --embeddings-dir or both --metadata and --index.")
    if args.embeddings_dir is not None and (args.metadata is not None or args.index is not None):
        parser.error("--embeddings-dir cannot be combined with --metadata or --index.")
    try:
        prepare_data(args)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
