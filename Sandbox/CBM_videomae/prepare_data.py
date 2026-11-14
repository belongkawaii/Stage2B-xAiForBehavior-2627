"""Match VideoMAE rows to local clip folders and prepare the sandbox split."""

import argparse
import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path, PurePosixPath

import torch

from vlm_concept_matcher import discover_clips, sample_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    dataset = root / "Dataset"
    results = root / "Results"
    if dataset.exists() or (results / "backbone_features.pt").exists():
        parser.error("Use a fresh sandbox for data preparation.")

    source = torch.load(args.metadata, map_location="cpu", weights_only=True)
    features = source["features"]
    with args.index.open(encoding="utf-8-sig", newline="") as stream:
        index = list(csv.DictReader(stream))
    if (
        features.ndim != 2
        or len(features) != len(index)
        or not torch.isfinite(features).all()
        or [row["relative_path"] for row in index] != source["relative_paths"]
        or [int(row["sample_id"]) for row in index] != source["sample_ids"].tolist()
        or [int(row["label_id"]) for row in index] != source["labels"].tolist()
    ):
        raise ValueError("The CSV and embedding metadata must describe the same rows in the same order.")

    paths = [PurePosixPath(row["relative_path"].replace(chr(92), "/")) for row in index]
    video_ids = [path.with_suffix("").as_posix() for path in paths]
    if len(set(video_ids)) != len(video_ids):
        raise ValueError("Duplicate video IDs after removing video extensions.")
    clips = {clip["clip_id"]: clip for clip in discover_clips(args.dataset)}
    matched = [row for row, video_id in enumerate(video_ids) if video_id in clips]
    groups = defaultdict(list)
    for row in matched:
        video_id = video_ids[row]
        clip = clips[video_id]
        action = index[row]["label"]
        if action != clip["action_folder"]:
            raise ValueError(f"Action metadata differs for {video_id}.")
        groups[action].append(video_id)

    rng = random.Random(42)
    split = {"train": [], "validation": [], "test": []}
    for action, group in sorted(groups.items()):
        rng.shuffle(group)
        holdout = max(1, round(0.15 * len(group)))
        if len(group) <= 2 * holdout:
            raise ValueError(f"Not enough matching clips to split {action}.")
        split["validation"].extend(group[:holdout])
        split["test"].extend(group[holdout : 2 * holdout])
        split["train"].extend(group[2 * holdout :])

    for row in matched:
        clip = clips[video_ids[row]]
        destination = dataset / video_ids[row]
        destination.mkdir(parents=True, exist_ok=True)
        for path in sample_frames(clip["frames"], 4):
            shutil.copy2(path, destination / path.name)

    results.mkdir(exist_ok=True)
    torch.save({
        "artifact_type": "clip_backbone_features",
        "features": features[matched].contiguous(),
        "video_ids": [video_ids[row] for row in matched],
        "feature_config": {
            "model": source["model"],
            "source_fold": source["fold"],
            "provenance": "User-provided embeddings",
        },
    }, results / "backbone_features.pt")
    (results / "split.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    summary = {
        "embedding_rows": len(video_ids),
        "matched_clips": len(matched),
        "missing_video_ids": [video_id for video_id in video_ids if video_id not in clips],
        "matched_by_action": {action: len(group) for action, group in sorted(groups.items())},
        "split_sizes": {name: len(ids) for name, ids in split.items()},
        "frames_per_clip_limit": 4,
        "seed": 42,
    }
    (results / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
