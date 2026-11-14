"""Match Object/Relation concept candidates to frame-folder video clips with CLIP.

The script embeds sampled frames and concept text in CLIP's shared space, then
produces one clip-level cosine score per concept for a CBM. Action-folder
names are carried as metadata and Motion candidates use a separate pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CACHE_FORMAT_VERSION = 1

CATEGORY_ALIASES = {
    "object": "Object",
    "objects": "Object",
    "objectconcept": "Object",
    "objectconcepts": "Object",
    "obj": "Object",
    "entity": "Object",
    "entities": "Object",
    "relation": "Relation",
    "relations": "Relation",
    "relationconcept": "Relation",
    "relationconcepts": "Relation",
    "relate": "Relation",
    "relationship": "Relation",
    "relationships": "Relation",
    "motion": "Motion",
    "motions": "Motion",
    "motionconcept": "Motion",
    "motionconcepts": "Motion",
    "action": "Motion",
    "actions": "Motion",
    "behavior": "Motion",
    "behaviour": "Motion",
}


@dataclass(frozen=True)
class Candidate:
    category: str
    candidate_id: str
    name: str
    definition: str
    prompts: tuple[str, ...]


def _normalise_key(value: Any) -> str:
    return re.sub(r"[^a-z]", "", str(value).casefold())


def _category_from_value(value: Any) -> str | None:
    if value is None:
        return None
    return CATEGORY_ALIASES.get(_normalise_key(value))


def _category_from_id(value: Any) -> str | None:
    identifier = str(value or "").strip().upper()
    short_id = re.fullmatch(r"([ORM])[_-]?\d+", identifier)
    if short_id:
        return {"O": "Object", "R": "Relation", "M": "Motion"}[short_id[1]]
    if identifier.startswith(("OBJECT_", "OBJ_", "OBJECT-", "OBJ-")):
        return "Object"
    if identifier.startswith(("RELATION_", "RELATE_", "REL_", "RELATION-", "RELATE-", "REL-")):
        return "Relation"
    if identifier.startswith(("MOTION_", "ACTION_", "MOTION-", "ACTION-")):
        return "Motion"
    return None


def _first_value(item: dict[str, Any], keys: Iterable[str]) -> Any:
    lowered = {str(key).casefold(): value for key, value in item.items()}
    for key in keys:
        value = lowered.get(key.casefold())
        if value is not None and str(value).strip():
            return value
    return None


def _looks_like_candidate(item: dict[str, Any]) -> bool:
    return _first_value(item, ("concept", "name", "label", "concept_name")) is not None


def _make_candidate(item: dict[str, Any], inherited_category: str | None) -> Candidate | None:
    name_value = _first_value(item, ("concept", "name", "label", "concept_name"))
    if name_value is None:
        return None

    identifier = _first_value(item, ("id", "concept_id", "candidate_id"))
    explicit_category = _first_value(item, ("category", "type", "group", "topic"))
    category = (
        _category_from_value(explicit_category)
        or _category_from_id(identifier)
        or inherited_category
    )
    if category is None:
        return None

    name = str(name_value).strip()
    definition_value = _first_value(item, ("definition", "description", "meaning", "text"))
    definition = str(definition_value).strip() if definition_value is not None else ""
    candidate_id = str(identifier).strip() if identifier is not None else ""

    description = definition or name
    if category == "Object":
        prompts = (
            f"A classroom photo containing {name}. {description}",
            f"A classroom scene with the object {name}. {description}",
            f"A photo of {name} in a classroom. {description}",
        )
    else:
        prompts = (
            f"A classroom photo showing this relation: {description}",
            f"In a classroom, {description}",
            f"A photo of a classroom where {description}",
        )
    return Candidate(category, candidate_id, name, definition, prompts)


def _candidate_content(candidate: Candidate) -> tuple[str, str, str]:
    return (
        candidate.category,
        " ".join(candidate.name.casefold().split()),
        " ".join(candidate.definition.casefold().split()),
    )


def load_candidates(path: Path) -> tuple[list[Candidate], int]:
    with path.open("r", encoding="utf-8-sig") as source:
        data = json.load(source)

    found: list[Candidate] = []
    motion_count = 0

    def visit(value: Any, inherited_category: str | None = None) -> None:
        nonlocal motion_count
        if isinstance(value, list):
            for item in value:
                visit(item, inherited_category)
            return
        if not isinstance(value, dict):
            return

        if _looks_like_candidate(value):
            candidate = _make_candidate(value, inherited_category)
            if candidate is None:
                raise ValueError(
                    f"Cannot infer Object/Relation/Motion category for candidate: {value!r}. "
                    "Add a category field or put it under an Object/Relation key."
                )
            if candidate.category == "Motion":
                motion_count += 1
            else:
                found.append(candidate)
            return

        for key, child in value.items():
            key_category = _category_from_value(key)
            visit(child, key_category or inherited_category)

    visit(data)

    if not found:
        suffix = " Motion entries were skipped." if motion_count else ""
        raise ValueError(
            "No Object or Relation candidates were found in the input JSON."
            f"{suffix} Add Object and/or Relation arrays; see README_VLM_CONCEPT_MATCHING.md."
        )

    # Reserve explicit IDs before allocating IDs for legacy entries without them.
    explicit_contents = set()
    explicit_ids = {}
    for candidate in found:
        if not candidate.candidate_id:
            continue
        id_key = candidate.candidate_id.casefold()
        content = _candidate_content(candidate)
        if id_key in explicit_ids and explicit_ids[id_key] != content:
            raise ValueError(f"Conflicting definitions for concept ID {candidate.candidate_id!r}.")
        explicit_ids[id_key] = content
        explicit_contents.add(content)

    unique: list[Candidate] = []
    seen_ids: set[str] = set()
    seen_content = explicit_contents.copy()
    next_id = 1
    for candidate in found:
        if candidate.candidate_id:
            id_key = candidate.candidate_id.casefold()
            if id_key in seen_ids:
                continue
            seen_ids.add(id_key)
        else:
            content = _candidate_content(candidate)
            if content in seen_content:
                continue
            seen_content.add(content)
            prefix = candidate.category.upper()
            while f"{prefix}_{next_id:04d}".casefold() in explicit_ids:
                next_id += 1
            candidate = replace(candidate, candidate_id=f"{prefix}_{next_id:04d}")
            next_id += 1
        unique.append(candidate)
    return unique, motion_count


def natural_sort_key(path: Path) -> tuple[tuple[int, Any], ...]:
    parts = re.split(r"(\d+)", path.name.casefold())
    return tuple((1, int(part)) if part.isdigit() else (0, part) for part in parts)


def discover_clips(dataset_dir: Path) -> list[dict[str, Any]]:
    """Collect image files by their immediate parent directory (one parent = one clip)."""
    grouped: dict[Path, list[Path]] = defaultdict(list)
    for path in dataset_dir.rglob("*"):
        if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS:
            grouped[path.parent].append(path)

    clips: list[dict[str, Any]] = []
    for folder, frames in grouped.items():
        relative = folder.relative_to(dataset_dir)
        parts = relative.parts
        clips.append(
            {
                "folder": folder,
                "clip_id": relative.as_posix(),
                "action_folder": parts[0] if len(parts) >= 2 else None,
                "frames": sorted(frames, key=natural_sort_key),
            }
        )
    return sorted(clips, key=lambda clip: clip["clip_id"].casefold())


def select_split_clips(clips: list[dict[str, Any]], split_path: Path) -> list[dict[str, Any]]:
    with split_path.open(encoding="utf-8-sig") as stream:
        split = json.load(stream)
    if not isinstance(split, dict):
        raise ValueError(f"{split_path}: expected an object with train, validation and test arrays.")
    selected_ids: set[str] = set()
    for name in ("train", "validation", "test"):
        ids = split.get(name)
        if not isinstance(ids, list) or not all(isinstance(clip_id, str) and clip_id for clip_id in ids):
            raise ValueError(f"{split_path}: {name} must be an array of nonempty clip ID strings.")
        for clip_id in ids:
            if clip_id in selected_ids:
                raise ValueError(f"{split_path}: duplicate clip ID {clip_id!r}.")
            selected_ids.add(clip_id)
    if not selected_ids:
        raise ValueError(f"{split_path}: no clip IDs in train, validation or test.")
    available_ids = {clip["clip_id"] for clip in clips}
    missing = sorted(selected_ids - available_ids)
    if missing:
        raise ValueError(f"{split_path}: {len(missing)} clip ID(s) missing from the dataset, for example {missing[:3]}.")
    return [clip for clip in clips if clip["clip_id"] in selected_ids]


def sample_frames(frame_paths: list[Path], max_frames: int) -> list[Path]:
    """Uniformly sample frames; max_frames <= 0 means use every frame."""
    if max_frames <= 0 or len(frame_paths) <= max_frames:
        return frame_paths
    if max_frames == 1:
        return [frame_paths[len(frame_paths) // 2]]
    indices = [round(i * (len(frame_paths) - 1) / (max_frames - 1)) for i in range(max_frames)]
    return [frame_paths[index] for index in indices]


def _extract_features(output: Any, torch: Any, modality: str) -> Any:
    """Handle both tensor-returning and ModelOutput-returning Transformers versions."""
    if torch.is_tensor(output):
        return output
    for attribute in (f"{modality}_embeds", "pooler_output"):
        value = getattr(output, attribute, None)
        if value is not None and torch.is_tensor(value):
            return value
    if isinstance(output, (tuple, list)) and output:
        # Transformers may return (last_hidden_state, projected_pooler_output, ...).
        if len(output) > 1 and torch.is_tensor(output[1]) and output[1].ndim == 2:
            return output[1]
        if torch.is_tensor(output[0]):
            return output[0]
    raise TypeError(f"Could not read {modality} features from Transformers output {type(output)!r}")


def encode_texts(candidates: list[Candidate], model: Any, processor: Any, device: Any,
                 torch: Any, batch_size: int) -> Any:
    import torch.nn.functional as functional

    flat_prompts = [prompt for candidate in candidates for prompt in candidate.prompts]
    encoded_chunks = []
    for start in range(0, len(flat_prompts), batch_size):
        prompts = flat_prompts[start : start + batch_size]
        inputs = processor(text=prompts, padding=True, truncation=True, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items() if torch.is_tensor(value)}
        with torch.inference_mode():
            output = model.get_text_features(**inputs)
        features = _extract_features(output, torch, "text")
        encoded_chunks.append(functional.normalize(features.float(), dim=-1).cpu())

    import torch as torch_module

    prompt_features = torch_module.cat(encoded_chunks, dim=0)
    prompt_features = prompt_features.reshape(len(candidates), len(candidates[0].prompts), -1)
    # Average prompt templates per concept, then re-normalize into the shared space.
    return functional.normalize(prompt_features.mean(dim=1), dim=-1)


def encode_clip_frames(frame_paths: list[Path], model: Any, processor: Any, device: Any,
                       torch: Any, batch_size: int) -> tuple[Any, list[Path]]:
    import torch.nn.functional as functional
    from PIL import Image
    import torch as torch_module

    features = []
    valid_paths: list[Path] = []
    for start in range(0, len(frame_paths), batch_size):
        paths = frame_paths[start : start + batch_size]
        images = []
        batch_paths = []
        for path in paths:
            try:
                with Image.open(path) as opened:
                    images.append(opened.convert("RGB"))
                batch_paths.append(path)
            except Exception as error:  # A corrupt frame should not discard its entire clip.
                print(f"[warning] Cannot read frame {path}: {error}", file=sys.stderr)
        if not images:
            continue

        inputs = processor(images=images, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items() if torch.is_tensor(value)}
        with torch.inference_mode():
            output = model.get_image_features(**inputs)
        image_features = _extract_features(output, torch, "image")
        features.append(functional.normalize(image_features.float(), dim=-1).cpu())
        valid_paths.extend(batch_paths)

    if not features:
        return torch_module.empty((0, 0)), []
    return torch_module.cat(features, dim=0), valid_paths


def _stable_digest(value: Any) -> str:
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _frame_fingerprint(path: Path) -> dict[str, Any]:
    try:
        stat = path.stat()
        return {
            "path": str(path.resolve()),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    except OSError:
        # A frame may be removed after discovery. Its missing state must not
        # accidentally reuse a cache entry from when it was present.
        return {"path": str(path.resolve()), "missing": True}


def _local_model_fingerprint(model_name: str) -> list[dict[str, Any]] | None:
    model_dir = Path(model_name).expanduser()
    if not model_dir.is_dir():
        return None
    fingerprints = []
    for path in sorted(model_dir.iterdir(), key=lambda item: item.name.casefold()):
        if not path.is_file():
            continue
        if (
            path.name in {"config.json", "model.safetensors", "pytorch_model.bin"}
            or path.name.endswith(".safetensors")
            or (path.name.startswith("pytorch_model") and path.suffix == ".bin")
        ):
            fingerprints.append(_frame_fingerprint(path))
    return fingerprints


def _clip_cache_key(clip_id: str, frame_paths: list[Path], model: Any,
                    model_name: str, processor: Any, device_type: str,
                    batch_size: int,
                    local_model_files: list[dict[str, Any]] | None) -> str:
    image_processor = getattr(processor, "image_processor", None)
    processor_config = (
        image_processor.to_dict()
        if image_processor is not None and hasattr(image_processor, "to_dict")
        else type(processor).__name__
    )
    return _stable_digest(
        {
            "cache_format": CACHE_FORMAT_VERSION,
            "clip_id": clip_id,
            "model": model_name,
            "model_revision": getattr(getattr(model, "config", None), "_commit_hash", None),
            "local_model_files": local_model_files,
            "processor": processor_config,
            "device_type": device_type,
            "batch_size": batch_size,
            "frames": [_frame_fingerprint(path) for path in frame_paths],
        }
    )


def _load_cached_clip_features(cache_path: Path, cache_key: str, torch: Any
                               ) -> tuple[Any, list[Path]] | None:
    if not cache_path.is_file():
        return None
    try:
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        features = payload.get("features")
        valid_paths = payload.get("valid_paths")
        if (
            payload.get("cache_key") != cache_key
            or not torch.is_tensor(features)
            or features.ndim != 2
            or not isinstance(valid_paths, list)
            or features.shape[0] != len(valid_paths)
        ):
            return None
        return features.float(), [Path(path) for path in valid_paths]
    except Exception as error:
        print(f"[warning] Ignoring unreadable embedding cache {cache_path}: {error}", file=sys.stderr)
        return None


def _save_cached_clip_features(cache_path: Path, cache_key: str, features: Any,
                               valid_paths: list[Path], torch: Any) -> None:
    temporary_path: Path | None = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=cache_path.parent, prefix=f"{cache_path.stem}_", suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        torch.save(
            {
                "cache_key": cache_key,
                "features": features.float().cpu(),
                "valid_paths": [str(path) for path in valid_paths],
            },
            temporary_path,
        )
        temporary_path.replace(cache_path)
    except Exception as error:
        # Cache failures should not prevent the actual VLM matching run.
        print(f"[warning] Could not save embedding cache {cache_path}: {error}", file=sys.stderr)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def round_score(value: float) -> float:
    return round(float(value), 6)


def run(args: argparse.Namespace) -> Path:
    try:
        import torch
        from transformers import AutoProcessor, CLIPModel
    except ImportError as error:
        raise RuntimeError(
            "Missing dependency. Install PyTorch, Transformers, and Pillow; see "
            "README_VLM_CONCEPT_MATCHING.md."
        ) from error

    dataset_dir = args.dataset.expanduser().resolve()
    candidates_path = args.candidates.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    training_output = getattr(args, "training_output", None)
    training_output_path = training_output.expanduser().resolve() if training_output else None
    clip_split_json = getattr(args, "clip_split_json", None)
    clip_split_path = clip_split_json.expanduser().resolve() if clip_split_json else None
    cache_dir = (
        None
        if args.no_embedding_cache
        else (args.cache_dir.expanduser().resolve() if args.cache_dir else output_path.parent / ".vlm_embedding_cache")
    )
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    if not candidates_path.is_file():
        raise FileNotFoundError(f"Candidate JSON not found: {candidates_path}")
    if candidates_path == output_path:
        raise ValueError("--output must differ from --candidates.")
    if clip_split_path is not None and clip_split_path in (output_path, training_output_path):
        raise ValueError("Output files must differ from --clip-split-json.")
    if output_path.is_dir():
        raise ValueError("--output must point to a file.")
    if training_output_path is not None:
        if training_output_path in (candidates_path, output_path):
            raise ValueError("--training-output must differ from --candidates and --output.")
        if training_output_path.is_dir():
            raise ValueError("--training-output must point to a file.")
        if training_output_path in output_path.parents or output_path in training_output_path.parents:
            raise ValueError("Neither output file can be a parent directory of the other.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if not 0 < args.topk_fraction <= 1:
        raise ValueError("--topk-fraction must be in (0, 1]")
    if not -1 <= args.threshold <= 1:
        raise ValueError("--threshold must be in [-1, 1]")
    if args.min_support_frames < 1:
        raise ValueError("--min-support-frames must be at least 1")
    if args.evidence_frames < 1:
        raise ValueError("--evidence-frames must be at least 1")
    if args.max_clips is not None and args.max_clips < 1:
        raise ValueError("--max-clips must be at least 1 when provided")

    candidates, skipped_motion_count = load_candidates(candidates_path)
    clips = discover_clips(dataset_dir)
    clips_discovered = len(clips)
    if clip_split_path is not None:
        clips = select_split_clips(clips, clip_split_path)
    if args.max_clips is not None:
        clips = clips[: args.max_clips]
    if not clips:
        raise ValueError(f"No frame folders found under {dataset_dir}")

    if args.device == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_name = args.device
    device = torch.device(device_name)
    print(f"Loading {args.model} on {device_name} ...")
    model = CLIPModel.from_pretrained(args.model, local_files_only=args.local_files_only)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=args.local_files_only)
    model.to(device)
    model.eval()
    local_model_files = _local_model_fingerprint(args.model)

    print(f"Encoding {len(candidates)} Object/Relation candidates ...")
    text_features = encode_texts(
        candidates, model, processor, device, torch, args.batch_size
    )
    candidate_stats: list[dict[str, Any]] = [
        {"score_sum": 0.0, "best_score": -math.inf, "matched_clips": [], "clip_scores": []}
        for _ in candidates
    ]
    concept_order = [
        {"concept_id": candidate.candidate_id, "concept": candidate.name, "category": candidate.category}
        for candidate in candidates
    ]
    clip_results: list[dict[str, Any]] = []
    training_scores: list[Any] = []
    skipped_clips: list[dict[str, Any]] = []
    cache_hits = 0
    cache_misses = 0

    for clip_index, clip in enumerate(clips, start=1):
        selected_paths = sample_frames(clip["frames"], args.max_frames_per_clip)
        cache_path = None
        cache_key = None
        cached_features = None
        if cache_dir is not None:
            cache_key = _clip_cache_key(
                clip["clip_id"], selected_paths, model, args.model, processor,
                device.type, args.batch_size, local_model_files,
            )
            cache_path = cache_dir / f"{cache_key}.pt"
            cached_features = _load_cached_clip_features(cache_path, cache_key, torch)

        if cached_features is not None:
            image_features, valid_paths = cached_features
            cache_hits += 1
        else:
            image_features, valid_paths = encode_clip_frames(
                selected_paths, model, processor, device, torch, args.batch_size
            )
            if cache_dir is not None:
                cache_misses += 1
                if len(valid_paths) > 0 and cache_path is not None and cache_key is not None:
                    _save_cached_clip_features(
                        cache_path, cache_key, image_features, valid_paths, torch
                    )
        if len(valid_paths) == 0:
            print(f"[warning] Skipping clip with no readable frames: {clip['clip_id']}", file=sys.stderr)
            skipped_clips.append({
                "video_id": clip["clip_id"],
                "action_folder": clip["action_folder"],
                "reason": "no_readable_sampled_frames",
                "selected_frame_count": len(selected_paths),
            })
            continue

        similarities = (image_features @ text_features.T).clamp(-1, 1)
        if args.aggregation == "mean-embedding":
            clip_embedding = torch.nn.functional.normalize(image_features.mean(dim=0), dim=0)
            clip_scores = (clip_embedding @ text_features.T).clamp(-1, 1)
        else:
            top_count = math.ceil(len(valid_paths) * args.topk_fraction)
            clip_scores = similarities.topk(k=top_count, dim=0).values.mean(dim=0)

        if not torch.isfinite(clip_scores).all():
            raise ValueError(f"Non-finite activation score for clip {clip['clip_id']!r}.")
        if training_output_path is not None:
            training_scores.append(clip_scores.detach().to(device="cpu", dtype=torch.float32))
        scores = clip_scores.tolist()
        activation_vector = [round_score(score) for score in scores]
        support_counts = (similarities >= args.threshold).sum(dim=0).tolist()
        concept_activations = [
            {"concept_id": candidate.candidate_id, "concept": candidate.name, "score": score}
            for candidate, score in zip(candidates, activation_vector)
        ]
        clip_matches: list[dict[str, Any]] = []
        evidence_count = min(args.evidence_frames, len(valid_paths))

        for candidate_index, (candidate, score, support_count) in enumerate(zip(candidates, scores, support_counts)):
            rounded_score = activation_vector[candidate_index]
            is_present = score >= args.threshold and support_count >= args.min_support_frames
            stat = candidate_stats[candidate_index]
            stat["score_sum"] += score
            stat["best_score"] = max(stat["best_score"], score)
            if args.include_clip_scores:
                stat["clip_scores"].append(
                    {
                        "clip_id": clip["clip_id"],
                        "score": rounded_score,
                        "support_frames_over_threshold": support_count,
                    }
                )

            if not is_present:
                continue

            evidence_values, evidence_indices = similarities[:, candidate_index].topk(k=evidence_count)
            evidence = [
                {
                    "frame": valid_paths[int(frame_index)].name,
                    "cosine_similarity": round_score(frame_score),
                }
                for frame_score, frame_index in zip(evidence_values.tolist(), evidence_indices.tolist())
            ]
            matched = {
                "clip_id": clip["clip_id"],
                "action_folder": clip["action_folder"],
                "score": rounded_score,
                "support_frames_over_threshold": support_count,
                "sampled_frame_count": len(valid_paths),
                "evidence_frames": evidence,
            }
            stat["matched_clips"].append(matched)
            clip_matches.append(
                {
                    "id": candidate.candidate_id,
                    "category": candidate.category,
                    "concept": candidate.name,
                    "score": rounded_score,
                    "support_frames_over_threshold": support_count,
                    "evidence_frames": evidence,
                }
            )

        clip_results.append(
            {
                "video_id": clip["clip_id"],
                "clip_id": clip["clip_id"],
                "action_folder": clip["action_folder"],
                "frame_count": len(clip["frames"]),
                "sampled_frame_count": len(valid_paths),
                "concept_activations": concept_activations,
                "activation_vector": activation_vector,
                "matches": sorted(clip_matches, key=lambda item: item["score"], reverse=True),
            }
        )
        if clip_index % 25 == 0 or clip_index == len(clips):
            print(f"Processed {clip_index}/{len(clips)} clips")

    all_candidate_results: dict[str, list[dict[str, Any]]] = {"Object": [], "Relation": []}
    final_concepts: dict[str, list[dict[str, Any]]] = {"Object": [], "Relation": []}
    clips_scored = len(clip_results)
    if not clips_scored:
        raise ValueError(f"No readable sampled frames in any of the {len(clips)} selected clips.")
    for candidate, stat in zip(candidates, candidate_stats):
        matches = stat["matched_clips"]
        candidate_result = {
            "id": candidate.candidate_id,
            "concept": candidate.name,
            "definition": candidate.definition,
            "present_in_dataset": bool(matches),
            "matched_clip_count": len(matches),
            "clip_prevalence": round_score(len(matches) / clips_scored),
            "mean_clip_score": round_score(stat["score_sum"] / clips_scored),
            "mean_score_when_matched": round_score(
                sum(item["score"] for item in matches) / len(matches)
            ) if matches else None,
            "best_clip_score": round_score(stat["best_score"]),
            "matched_clips": matches,
        }
        if args.include_clip_scores:
            candidate_result["clip_scores"] = stat["clip_scores"]
        all_candidate_results[candidate.category].append(candidate_result)
        if matches:
            final_concepts[candidate.category].append(
                {key: value for key, value in candidate_result.items() if key != "clip_scores"}
            )

    result = {
        "schema_version": "2.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(dataset_dir),
            "clip_count_discovered": clips_discovered,
            "clip_count_selected": len(clips),
            "clip_count_scored": clips_scored,
            "action_folder_names_used_as_evidence": False,
        },
        "model": {
            "name": args.model,
            "revision": getattr(getattr(model, "config", None), "_commit_hash", None),
            "architecture": "CLIP image-text dual encoder",
            "device": device_name,
        },
        "embedding_cache": {
            "enabled": cache_dir is not None,
            "directory": str(cache_dir) if cache_dir is not None else None,
            "clip_cache_hits": cache_hits,
            "clip_cache_misses": cache_misses,
            "format_version": CACHE_FORMAT_VERSION if cache_dir is not None else None,
        },
        "matching": {
            "similarity": "cosine similarity between L2-normalized image and text embeddings",
            "aggregation": args.aggregation,
            "clip_aggregation": (
                "cosine similarity with the L2-normalized mean frame embedding"
                if args.aggregation == "mean-embedding"
                else "mean of the highest-scoring frame fraction"
            ),
            "topk_fraction": args.topk_fraction,
            "threshold": args.threshold,
            "min_support_frames": args.min_support_frames,
            "max_frames_per_clip": args.max_frames_per_clip,
            "all_candidate_clip_scores_saved": args.include_clip_scores,
            "note": "Scores are similarities, not calibrated probabilities. Tune the threshold on labeled validation clips.",
        },
        "candidate_source": str(candidates_path),
        "motion_candidates_skipped": skipped_motion_count,
        "concept_order": concept_order,
        "concepts": final_concepts,
        "candidate_audit": all_candidate_results,
        "clip_results": clip_results,
        "skipped_clips": skipped_clips,
    }
    if clip_split_path is not None:
        result["dataset"]["clip_split_json"] = str(clip_split_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    training_temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent, suffix=".tmp", delete=False,
        ) as destination:
            temporary_path = Path(destination.name)
            json.dump(result, destination, ensure_ascii=False, indent=2, allow_nan=False)
            destination.write("\n")
        if training_output_path is not None:
            training_output_path.parent.mkdir(parents=True, exist_ok=True)
            training_data = {
                "schema_version": "1.0",
                "artifact_type": "vlm_concept_activations",
                "created_at_utc": result["created_at_utc"],
                "activations": torch.stack(training_scores),
                "video_ids": [clip["video_id"] for clip in clip_results],
                "concept_order": concept_order,
                "action_folders": [clip["action_folder"] for clip in clip_results],
                "model": result["model"],
                "matching": result["matching"],
                "dataset": result["dataset"],
                "candidate_source": str(candidates_path),
            }
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=training_output_path.parent, suffix=".tmp", delete=False,
            ) as destination:
                training_temporary_path = Path(destination.name)
                torch.save(training_data, destination)
            training_temporary_path.replace(training_output_path)
        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        if training_temporary_path is not None:
            training_temporary_path.unlink(missing_ok=True)
    print(f"Wrote concept activation vectors and matching evidence to {output_path}")
    if training_output_path is not None:
        print(
            f"Wrote training activations ({clips_scored} clips x {len(candidates)} concepts) "
            f"to {training_output_path}"
        )
    print(
        "Detected concepts: "
        f"Object={len(final_concepts['Object'])}, Relation={len(final_concepts['Relation'])}"
    )
    return output_path


def build_parser() -> argparse.ArgumentParser:
    project_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Match Object and Relation candidate concepts to frame-folder video clips using CLIP."
    )
    parser.add_argument(
        "--dataset", type=Path, default=project_dir / "Dataset" / "EduAction_img",
        help="Root directory containing action/clip/frame image folders.",
    )
    parser.add_argument(
        "--clip-split-json", type=Path,
        help="Process only clip IDs listed in the train, validation and test arrays of this JSON file.",
    )
    parser.add_argument(
        "--candidates", type=Path, required=True,
        help="LLM candidate JSON containing Object and/or Relation concept arrays.",
    )
    parser.add_argument(
        "--output", type=Path, default=project_dir / "Results" / "concepts_final.json",
        help="Output JSON path.",
    )
    parser.add_argument(
        "--training-output", type=Path,
        help="Optional PyTorch .pt file containing the clip-by-concept activation matrix and its row and column IDs.",
    )
    parser.add_argument(
        "--model", default="openai/clip-vit-base-patch32",
        help="Hugging Face CLIP checkpoint (first online run downloads it).",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a torch device string.")
    parser.add_argument("--batch-size", type=int, default=32, help="Image/text encoding batch size.")
    parser.add_argument(
        "--max-frames-per-clip", type=int, default=16,
        help="Uniformly sampled frames per clip; use 0 to encode every frame.",
    )
    parser.add_argument(
        "--aggregation", choices=("topk", "mean-embedding"), default="topk",
        help="Pool the highest frame scores per concept, or compare one mean clip embedding to each concept.",
    )
    parser.add_argument(
        "--topk-fraction", type=float, default=0.2,
        help="For topk aggregation, average the highest-scoring fraction of sampled frames.",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.25,
        help="Cosine similarity threshold; tune on a labeled validation set.",
    )
    parser.add_argument(
        "--min-support-frames", type=int, default=1,
        help="Require this many sampled frames to individually reach --threshold.",
    )
    parser.add_argument(
        "--evidence-frames", type=int, default=3,
        help="Number of highest-scoring frames to preserve as evidence for each match.",
    )
    parser.add_argument(
        "--max-clips", type=int, default=None,
        help="Optional cap for a partial run; omit to process all discovered clips.",
    )
    parser.add_argument(
        "--local-files-only", action="store_true",
        help="Load model files from the local Hugging Face cache without network access.",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=None,
        help="Directory for reusable per-clip image embeddings (default: output folder/.vlm_embedding_cache).",
    )
    parser.add_argument(
        "--no-embedding-cache", action="store_true",
        help="Disable reading and writing cached image embeddings.",
    )
    parser.add_argument(
        "--include-clip-scores", action="store_true",
        help="Save each candidate's score for every scored clip in candidate_audit for threshold calibration.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
