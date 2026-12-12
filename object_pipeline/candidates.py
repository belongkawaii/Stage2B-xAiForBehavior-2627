"""Load an Object-only vocabulary independently of the previous Relation pipeline."""

from __future__ import annotations

import json
from pathlib import Path


def load_candidates(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict) or not isinstance(payload.get("Object"), list):
        raise ValueError("Candidates must be a JSON object containing an Object array.")
    # Reject rather than accidentally execute or carry other concept branches.
    if any(str(key).casefold() in {"relation", "motion", "relate"} for key in payload):
        raise ValueError("This sandbox accepts Object concepts only.")
    result, ids, names = [], set(), set()
    for entry in payload["Object"]:
        if not isinstance(entry, dict):
            raise ValueError("Every Object entry must be an object.")
        identifier = str(entry.get("ID", entry.get("concept_id", ""))).strip()
        name = str(entry.get("Concept", entry.get("concept", ""))).strip()
        definition = str(entry.get("Definition", entry.get("definition", ""))).strip()
        labels = entry.get("detector_labels", [])
        enabled = entry.get("enabled_for_tracking", True)
        matching_prompts = entry.get("matching_prompts")
        if matching_prompts is not None and (not isinstance(matching_prompts, list) or len(matching_prompts) != 3
                or any(not isinstance(value, str) or not value.strip() for value in matching_prompts)):
            raise ValueError(f"matching_prompts must contain exactly three nonempty strings: {name}")
        if not isinstance(enabled, bool):
            raise ValueError(f"enabled_for_tracking must be a boolean: {name}")
        if not identifier or not name or identifier.casefold() in ids or name.casefold() in names:
            raise ValueError("Object IDs and names must be nonempty and unique.")
        if not isinstance(labels, list) or any(not isinstance(x, str) or not x.strip() for x in labels):
            raise ValueError(f"detector_labels must be a list of nonempty strings: {name}")
        ids.add(identifier.casefold())
        names.add(name.casefold())
        result.append({
            "concept_id": identifier, "concept": name, "definition": definition or name,
            "detector_labels": list(dict.fromkeys(x.strip() for x in labels)),
            "mapping_note": entry.get("mapping_note"),
            "enabled_for_tracking": enabled,
            **({"matching_prompts": matching_prompts} if matching_prompts is not None else {}),
        })
    if not result:
        raise ValueError("At least one Object concept is required.")
    return result


def select_tracking_candidates(candidates: list[dict], included: list[str] | None = None) -> list[dict]:
    """Select important concepts without allowing disabled furniture through aliases."""
    if not included:
        selected = [candidate for candidate in candidates if candidate.get("enabled_for_tracking", True)]
    else:
        selected = []
        by_key = {value.casefold(): candidate for candidate in candidates
                  for value in (candidate["concept_id"], candidate["concept"])}
        for value in included:
            candidate = by_key.get(value.strip().casefold())
            if candidate is None:
                raise ValueError(f"Unknown Object concept: {value}")
            if not candidate.get("enabled_for_tracking", True):
                raise ValueError(f"Object concept is disabled for tracking: {value}")
            if candidate not in selected:
                selected.append(candidate)
    if not selected:
        raise ValueError("At least one important Object concept must be enabled for tracking.")
    return selected


def detector_coverage(candidates: list[dict], labels: list[str]) -> dict:
    available = set(labels)
    entries = []
    for candidate in candidates:
        supported = [label for label in candidate["detector_labels"] if label in available]
        entries.append({
            **candidate, "proposal_supported": bool(supported),
            "available_detector_labels": supported,
            "unknown_detector_labels": sorted(set(candidate["detector_labels"]) - available),
        })
    return {
        "objects": entries,
        "unsupported_concepts": [entry["concept"] for entry in entries if not entry["proposal_supported"]],
        "note": "CLIP scores existing box crops. It cannot recover an object without a detector proposal. "
                "Mappings such as Desk to dining table are explicit approximations, not new detector classes.",
    }
