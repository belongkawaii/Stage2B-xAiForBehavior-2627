"""Match detected RGB object crops against the existing Object vocabulary.

Provenance: reuses the three Object text prompts, normalized prompt mean and
Transformers feature-output compatibility approach from
Research/Scripts/vlm_concept_matcher.py. Matching is per detected crop rather
than a clip-level presence score. No Relation or action label enters the model.
"""

from __future__ import annotations

import math
from pathlib import Path


def extract_features(output, torch, modality):
    """Handle tensor and ModelOutput variants of Transformers CLIP methods."""
    if torch.is_tensor(output):
        return output
    for attribute in (f"{modality}_embeds", "pooler_output"):
        value = getattr(output, attribute, None)
        if value is not None and torch.is_tensor(value):
            return value
    if isinstance(output, (tuple, list)) and output:
        if len(output) > 1 and torch.is_tensor(output[1]) and output[1].ndim == 2:
            return output[1]
        if torch.is_tensor(output[0]):
            return output[0]
    raise TypeError(f"Could not read CLIP {modality} features from {type(output)!r}")


def object_prompts(candidate):
    if "matching_prompts" in candidate:
        return tuple(candidate["matching_prompts"])
    name = candidate["concept"]
    description = candidate.get("definition") or name
    return (
        f"A classroom photo containing {name}. {description}",
        f"A classroom scene with the object {name}. {description}",
        f"A photo of {name} in a classroom. {description}",
    )


class CropMatcher:
    """Local CLIP crop matcher with explicit detector-label compatibility.

    Imports and checkpoint loading are lazy. Unsupported labels retain None
    concept fields; their crop embeddings can still support appearance tracking.
    clip_similarity is a cosine similarity, not a calibrated probability.
    All supplied concepts compete for visual verification, including concepts
    incompatible with the detector label. Acceptance thresholds belong to the
    caller and are not applied by this matcher.
    """

    def __init__(self, model_path: Path, candidates: list[dict], device="cpu", batch_size=16):
        self.model_path = Path(model_path).expanduser().resolve()
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("CLIP batch size must be a positive integer.")
        self.device = str(device)
        self.batch_size = batch_size
        self.candidates = []
        identifiers = set()
        for candidate in candidates:
            identifier = str(candidate.get("concept_id", "")).strip()
            name = str(candidate.get("concept", "")).strip()
            labels = candidate.get("detector_labels", [])
            enabled = candidate.get("enabled_for_tracking", True)
            if not identifier or not name or identifier.casefold() in identifiers:
                raise ValueError("Object concepts need unique nonempty concept_id and concept fields.")
            if not isinstance(labels, list) or any(not isinstance(label, str) or not label.strip() for label in labels):
                raise ValueError("detector_labels must be a list of nonempty label strings.")
            if not isinstance(enabled, bool):
                raise ValueError("enabled_for_tracking must be a boolean.")
            identifiers.add(identifier.casefold())
            normalised = {
                "concept_id": identifier, "concept": name,
                "definition": str(candidate.get("definition", "")).strip(),
                "detector_labels": [label.strip() for label in labels],
                "enabled_for_tracking": enabled,
            }
            if "matching_prompts" in candidate:
                prompts = candidate["matching_prompts"]
                if (not isinstance(prompts, list) or len(prompts) != 3
                    or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts)):
                    raise ValueError("matching_prompts must contain exactly three nonempty strings.")
                normalised["matching_prompts"] = [prompt.strip() for prompt in prompts]
            self.candidates.append(normalised)
        self._model = self._processor = self._torch = self._functional = None
        self._text_features = None

    def compatible_indices(self, detector_label):
        label = str(detector_label).strip().casefold()
        return [index for index, candidate in enumerate(self.candidates)
                if label in {item.casefold() for item in candidate["detector_labels"]}]

    def metadata(self):
        return {
            "backend": "CLIP image-text crop matching",
            "model_path": str(self.model_path),
            "local_files_only": True,
            "device": self.device,
            "batch_size": self.batch_size,
            "concept_count": len(self.candidates),
            "prompts_per_concept": 3,
            "matching_prompt_override_ids": [item["concept_id"] for item in self.candidates if "matching_prompts" in item],
            "text_aggregation": "L2-normalized mean of normalized prompt embeddings",
            "score_type": "cosine_similarity_not_probability",
            "candidate_policy": "detector_compatibility_with_bounded_bottle_cup_correction",
            "semantic_correction": {
                "detector_labels": ["bottle", "cup"], "concepts": ["Bottle", "Cup"],
                "requires_global_winner": True, "requires_enabled_for_tracking": True,
            },
            "visual_verification": "supplied_vocabulary_competition",
            "global_margin": "assigned winner cosine minus best other supplied concept cosine",
            "acceptance_thresholds": "caller_configured_not_applied_by_matcher",
            "unsupported_label_policy": "unmatched_with_appearance_embedding",
            "single_candidate_margin": None,
            "model_loaded": self._model is not None,
        }

    def classify_scores(self, detector_label, scores):
        """Expose contradictory visual evidence with one bounded correction policy.

        A mapped concept remains a candidate rather than an accepted detection.
        In particular, a negative global margin lets the caller reject a label
        when a different supplied concept describes the crop better. The caller
        may include disabled concepts as distractors without accepting them.
        A globally winning, enabled Bottle/Cup concept may correct only a raw
        bottle/cup proposal. The raw detector label and score stay unchanged.
        """
        if len(scores) != len(self.candidates) or any(not math.isfinite(value) for value in scores):
            raise ValueError("CLIP scores must be finite and align with the supplied Object vocabulary.")
        result = {
            "matched_concept_id": None, "matched_concept": None,
            "clip_similarity": None, "clip_margin": None,
            "clip_global_best_concept_id": None, "clip_global_best_concept": None,
            "clip_global_best_similarity": None, "clip_global_margin": None,
            "concept_assignment": None, "association_label": None,
            "raw_compatible_concept_id": None, "raw_compatible_similarity": None,
        }
        if not scores:
            return result
        best = max(range(len(scores)), key=lambda index: scores[index])
        result.update({
            "clip_global_best_concept_id": self.candidates[best]["concept_id"],
            "clip_global_best_concept": self.candidates[best]["concept"],
            "clip_global_best_similarity": float(scores[best]),
        })
        compatible = self.compatible_indices(detector_label)
        if not compatible:
            return result
        ranked = sorted(compatible, key=lambda index: -scores[index])
        winner = ranked[0]
        result.update({
            "raw_compatible_concept_id": self.candidates[winner]["concept_id"],
            "raw_compatible_similarity": float(scores[winner]),
            "concept_assignment": "detector_compatible",
        })
        confusion_group = {"bottle", "cup"}
        eligible_group = [
            index for index, candidate in enumerate(self.candidates)
            if candidate["enabled_for_tracking"]
            and candidate["concept"].casefold() in confusion_group
            and confusion_group.intersection(label.casefold() for label in candidate["detector_labels"])
        ]
        if (str(detector_label).strip().casefold() in confusion_group
            and best != winner and best in eligible_group):
            winner = best
            ranked = sorted(eligible_group, key=lambda index: -scores[index])
            result["concept_assignment"] = "vlm_confusion_group_correction"
        result.update({
            "matched_concept_id": self.candidates[winner]["concept_id"],
            "matched_concept": self.candidates[winner]["concept"],
            "clip_similarity": float(scores[winner]),
            "association_label": self.candidates[winner]["concept_id"],
        })
        if len(ranked) > 1:
            result["clip_margin"] = float(scores[winner] - scores[ranked[1]])
        other_scores = [score for index, score in enumerate(scores) if index != winner]
        if other_scores:
            result["clip_global_margin"] = float(scores[winner] - max(other_scores))
        return result

    def _load(self):
        if self._model is not None:
            return
        if not self.model_path.is_dir():
            raise FileNotFoundError(f"Local CLIP model directory not found: {self.model_path}")
        try:
            import torch
            import torch.nn.functional as functional
            from transformers import AutoProcessor, CLIPModel
        except (ImportError, OSError) as error:
            raise RuntimeError("Crop matching requires local torch, transformers and Pillow dependencies.") from error
        model = CLIPModel.from_pretrained(str(self.model_path), local_files_only=True)
        processor = AutoProcessor.from_pretrained(str(self.model_path), local_files_only=True)
        model.to(self.device)
        model.eval()
        self._model, self._processor = model, processor
        self._torch, self._functional = torch, functional
        prompts = [prompt for candidate in self.candidates for prompt in object_prompts(candidate)]
        encoded = []
        for start in range(0, len(prompts), self.batch_size):
            inputs = processor(text=prompts[start:start + self.batch_size], padding=True,
                               truncation=True, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items() if torch.is_tensor(value)}
            with torch.inference_mode():
                raw = extract_features(model.get_text_features(**inputs), torch, "text")
            encoded.append(self._normalise(raw).cpu())
        if encoded:
            prompt_features = torch.cat(encoded, dim=0).reshape(len(self.candidates), 3, -1)
            self._text_features = self._normalise(prompt_features.mean(dim=1)).cpu()

    def _normalise(self, features):
        features = features.float()
        if features.ndim != 2 or not self._torch.isfinite(features).all():
            raise ValueError("CLIP must return finite two-dimensional feature embeddings.")
        if (features.norm(dim=-1) <= 1e-12).any():
            raise ValueError("CLIP returned an empty feature direction.")
        return self._functional.normalize(features, dim=-1)

    def match(self, image, detections):
        if not detections:
            return []
        image = image.convert("RGB")
        width, height = image.size
        crops, results = [], []
        for detection in detections:
            box = detection.get("bbox")
            if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(
                isinstance(value, (int, float)) and math.isfinite(value) for value in box
            ):
                raise ValueError("Every detection needs a finite xyxy bbox.")
            left = max(0, min(width, math.floor(box[0])))
            top = max(0, min(height, math.floor(box[1])))
            right = max(0, min(width, math.ceil(box[2])))
            bottom = max(0, min(height, math.ceil(box[3])))
            if right <= left or bottom <= top:
                raise ValueError("A detection bbox must overlap a nonempty image region.")
            crops.append(image.crop((left, top, right, bottom)))
            results.append({**detection, "appearance": None})
        self._load()
        torch = self._torch
        features = []
        for start in range(0, len(crops), self.batch_size):
            inputs = self._processor(images=crops[start:start + self.batch_size], return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items() if torch.is_tensor(value)}
            with torch.inference_mode():
                raw = extract_features(self._model.get_image_features(**inputs), torch, "image")
            features.append(self._normalise(raw).cpu())
        image_features = torch.cat(features, dim=0)
        for index, result in enumerate(results):
            feature = image_features[index]
            result["appearance"] = feature.tolist()
            scores = (self._text_features @ feature).clamp(-1, 1).tolist() if self.candidates else []
            result.update(self.classify_scores(result.get("detector_label", ""), scores))
        return results
