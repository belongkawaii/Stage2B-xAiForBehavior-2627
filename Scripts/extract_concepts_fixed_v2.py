import json
import re
import hashlib
from pathlib import Path

from ollama import chat

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


# =====================================================
# 1. CONFIGURATION
# =====================================================

DATASET_DIR = Path(r"D:\AI\Research\Dataset\EduAction_img")
OUTPUT_DIR = Path(r"D:\AI\Research\Concepts")

MODEL = "qwen3-vl:4b-instruct"

# Start with 8 frames. If the request exceeds context/memory,
# automatically retry with 4 frames and then 2 frames.
MAX_FRAMES_PER_CLIP = 8
FRAME_RETRY_LEVELS = [8, 4, 2]

# Context must be larger than the previous 8,596-token request.
NUM_CTX = 12288

# Image downscaling reduces visual-token usage.
RESIZE_IMAGES = True
MAX_IMAGE_SIDE = 768

# Smaller batches make consolidation less likely to exceed context.
CONSOLIDATION_BATCH_SIZE = 20
MAX_CONSOLIDATION_ROUNDS = 5

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = OUTPUT_DIR / "frame_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

STATE_PATH = OUTPUT_DIR / "extraction_state.json"
CANDIDATES_PATH = OUTPUT_DIR / "candidates_temp.json"


# =====================================================
# 2. FIND CLIP FOLDERS AND SAMPLE FRAMES
# =====================================================

def find_clip_folders(dataset_dir):
    """Find directories containing image frames; each is one clip."""
    clip_folders = []

    for folder in dataset_dir.rglob("*"):
        if not folder.is_dir():
            continue

        images = [
            f for f in folder.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        ]

        if images:
            clip_folders.append(folder)

    return sorted(clip_folders)


def sample_frames(clip_folder, max_frames=8):
    """Select evenly distributed frames in chronological filename order."""
    frames = sorted(
        f for f in clip_folder.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not frames:
        return []

    if len(frames) <= max_frames:
        return frames

    if max_frames <= 1:
        return [frames[len(frames) // 2]]

    indices = [
        round(i * (len(frames) - 1) / (max_frames - 1))
        for i in range(max_frames)
    ]
    return [frames[i] for i in indices]


def prepare_image(image_path):
    """
    Resize an image and cache it for lower visual-token usage.
    If Pillow is unavailable or resizing fails, use the original image.
    """
    if not RESIZE_IMAGES or not PIL_AVAILABLE:
        return str(image_path)

    identity = str(image_path.resolve()).encode("utf-8")
    key = hashlib.md5(identity).hexdigest()
    cached_path = CACHE_DIR / f"{key}.jpg"

    if cached_path.exists():
        return str(cached_path)

    try:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
            image.save(cached_path, format="JPEG", quality=88, optimize=True)
        return str(cached_path)
    except Exception as exc:
        print(f"Image resize warning for {image_path}: {exc}")
        return str(image_path)


# =====================================================
# 3. PROMPT AND JSON VALIDATION
# =====================================================

EXTRACTION_PROMPT = """
You are an expert in visual behavior analysis and concept acquisition
for educational videos.

Analyze the provided sequence of classroom frames.

Identify visually grounded concept candidates that actually appear
in the provided frames. There are exactly TWO categories:

1. MOTION:
Observable actions or physical movements performed by students
or other visible people.
Examples: Raising hand, Writing, Reading, Turning head,
Standing up, Walking, Nodding, Speaking.

2. RELATE:
Observable relationships between two or more entities,
including person-person and person-object relationships.
Examples: Student holding a book, Student facing teacher,
Student looking at board, Student interacting with another student,
Student sitting at desk.

IMPORTANT RULES:
- Only identify concepts supported by visual evidence.
- Analyze all frames together as a sequence.
- A motion should be supported by visible action or changes across
  frames. Do not infer motion from a single static posture when it
  cannot be established.
- Relationships must involve identifiable entities.
- Do not infer emotions, intentions, attention, intelligence,
  engagement or psychological states.
- Do not invent behaviors that are not visible.
- Do not use the folder name as evidence.
- Use concise, generalizable English concept names.
- Avoid duplicate or synonymous concepts.
- Include only concepts that can be visually grounded.

Return valid JSON only:
{
  "motion": [
    {
      "concept": "Raising hand",
      "definition": "A student lifts one or both arms upward."
    }
  ],
  "relate": [
    {
      "concept": "Student holding book",
      "definition": "A student maintains physical contact with a book using one or both hands."
    }
  ]
}

If no concept is supported, return empty arrays.
"""


def validate_concept_list(items, field_name):
    if not isinstance(items, list):
        raise ValueError(f'"{field_name}" must be a JSON array')

    cleaned = []
    for item in items:
        if not isinstance(item, dict):
            continue

        concept = item.get("concept")
        definition = item.get("definition")

        if isinstance(concept, str) and isinstance(definition, str):
            concept = concept.strip()
            definition = definition.strip()
            if concept and definition:
                cleaned.append({
                    "concept": concept,
                    "definition": definition
                })

    return cleaned


def parse_extraction_response(content):
    result = json.loads(content)
    if not isinstance(result, dict):
        raise ValueError("Model response must be a JSON object")

    return {
        "motion": validate_concept_list(result.get("motion", []), "motion"),
        "relate": validate_concept_list(result.get("relate", []), "relate")
    }


# =====================================================
# 4. EXTRACT CONCEPTS FROM ONE CLIP
# =====================================================

def extract_clip_concepts(clip_folder):
    """
    Try 8 frames, then 4, then 2 if the request fails.
    Returns concepts and the number of frames used.
    Raises an exception if every attempt fails.
    """
    last_error = None

    for frame_limit in FRAME_RETRY_LEVELS:
        frames = sample_frames(clip_folder, frame_limit)
        if not frames:
            return {
                "motion": [],
                "relate": [],
                "frames_used": 0
            }

        image_paths = [prepare_image(frame) for frame in frames]

        print(f"  Trying {len(frames)} frame(s), num_ctx={NUM_CTX}...")

        try:
            response = chat(
                model=MODEL,
                format="json",
                think=False,  # Ask Qwen3-VL not to put its response in a thinking-only field.
                stream=False,
                messages=[
                    {
                        "role": "user",
                        "content": EXTRACTION_PROMPT,
                        "images": image_paths
                    }
                ],
                options={
                    "temperature": 0,
                    "num_ctx": NUM_CTX
                }
            )

            # Keep the raw fields visible for diagnosis if the final answer is empty.
            raw_content = response.message.content or ""
            raw_thinking = getattr(response.message, "thinking", None) or ""

            if not raw_content.strip():
                print("\\n========== EMPTY FINAL CONTENT ==========")
                print("Model:", getattr(response, "model", MODEL))
                print("Done reason:", getattr(response, "done_reason", None))
                print("Prompt eval count:", getattr(response, "prompt_eval_count", None))
                print("Eval count:", getattr(response, "eval_count", None))
                print("Thinking field:", repr(raw_thinking[:2000]))
                print("Full response:", repr(response.model_dump()))
                print("==========================================\\n")
                raise ValueError(
                    "Ollama returned empty message.content. "
                    "See the diagnostic fields printed above."
                )

            print(f"  Model returned {len(raw_content)} characters.")
            result = parse_extraction_response(raw_content)
            result["frames_used"] = len(frames)
            return result

        except Exception as exc:
            last_error = exc
            print(f"  Attempt failed with {len(frames)} frame(s): {exc}")

    raise RuntimeError(
        f"All frame-count attempts failed for {clip_folder}. "
        f"Last error: {last_error}"
    )


# =====================================================
# 5. CHECKPOINT / RESUME
# =====================================================

def load_state():
    if not STATE_PATH.exists():
        return {"completed": {}, "failed": {}}

    try:
        with open(STATE_PATH, "r", encoding="utf-8") as file:
            state = json.load(file)

        if not isinstance(state, dict):
            raise ValueError("Invalid checkpoint format")

        state.setdefault("completed", {})
        state.setdefault("failed", {})
        return state

    except Exception as exc:
        print(f"Checkpoint warning; starting a new state file: {exc}")
        return {"completed": {}, "failed": {}}


def save_state(state):
    temp_path = STATE_PATH.with_suffix(".tmp")
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(state, file, ensure_ascii=False, indent=4)
    temp_path.replace(STATE_PATH)


def save_candidates_from_state(state):
    all_motion = []
    all_relate = []

    for result in state["completed"].values():
        all_motion.extend(result.get("motion", []))
        all_relate.extend(result.get("relate", []))

    with open(CANDIDATES_PATH, "w", encoding="utf-8") as file:
        json.dump(
            {"motion": all_motion, "relate": all_relate},
            file,
            ensure_ascii=False,
            indent=4
        )

    return all_motion, all_relate


def collect_all_candidates():
    clip_folders = find_clip_folders(DATASET_DIR)
    state = load_state()

    print("=" * 60)
    print(f"Dataset: {DATASET_DIR}")
    print(f"Total clips found: {len(clip_folders)}")
    print(f"Previously completed: {len(state['completed'])}")
    print("=" * 60)

    for index, clip in enumerate(clip_folders, start=1):
        clip_key = str(clip.relative_to(DATASET_DIR))

        # Skip only clips that completed successfully.
        if clip_key in state["completed"]:
            print(f"\nClip {index}/{len(clip_folders)} - SKIP (checkpoint): {clip_key}")
            continue

        print(f"\nClip {index}/{len(clip_folders)}")
        print(f"Analyzing: {clip_key}")

        try:
            result = extract_clip_concepts(clip)

            state["completed"][clip_key] = {
                "motion": result["motion"],
                "relate": result["relate"],
                "frames_used": result["frames_used"]
            }
            state["failed"].pop(clip_key, None)

            print(
                f"  Success: motion={len(result['motion'])}, "
                f"relate={len(result['relate'])}"
            )

        except Exception as exc:
            # Keep failures separate from valid empty predictions.
            state["failed"][clip_key] = str(exc)
            print(f"  FAILED: {exc}")

        save_state(state)
        save_candidates_from_state(state)

    all_motion, all_relate = save_candidates_from_state(state)

    print("\nExtraction summary:")
    print(f"Completed clips: {len(state['completed'])}/{len(clip_folders)}")
    print(f"Failed clips: {len(state['failed'])}")
    print(f"Motion candidates: {len(all_motion)}")
    print(f"Relate candidates: {len(all_relate)}")

    if state["failed"]:
        failed_path = OUTPUT_DIR / "failed_clips.json"
        with open(failed_path, "w", encoding="utf-8") as file:
            json.dump(state["failed"], file, ensure_ascii=False, indent=4)
        print(f"Failed clip list saved: {failed_path}")

    return all_motion, all_relate, state


# =====================================================
# 6. CONSOLIDATE CONCEPTS IN SMALL, SAFE BATCHES
# =====================================================

def consolidation_prompt(candidates, category):
    return f"""
You are an expert in concept acquisition.

Consolidate the supplied candidate concepts.
Category: {category.upper()}

Rules:
1. Merge concepts with the same visual meaning.
2. Remove exact duplicates and synonymous concepts.
3. Keep genuinely different observable actions or relationships.
4. Do not invent concepts or add concepts unsupported by the list.
5. Keep names concise and generalizable.
6. Definitions must be precise, objective and in English.
7. Describe observable visual evidence only.
8. Do not include emotions or psychological states.

Return valid JSON only:
{{
  "concepts": [
    {{
      "concept": "Raising hand",
      "definition": "A student lifts one or both arms upward."
    }}
  ]
}}

Candidate list:
{json.dumps(candidates, ensure_ascii=False)}
"""


def consolidate_batch(candidates, category):
    if not candidates:
        return []

    response = chat(
        model=MODEL,
        format="json",
        think=False,
        stream=False,
        messages=[
            {
                "role": "user",
                "content": consolidation_prompt(candidates, category)
            }
        ],
        options={
            "temperature": 0,
            "num_ctx": NUM_CTX
        }
    )

    result = json.loads(response.message.content)
    if not isinstance(result, dict):
        raise ValueError("Consolidation response must be a JSON object")

    return validate_concept_list(result.get("concepts", []), "concepts")


def consolidate_batch_safely(candidates, category):
    """
    If a consolidation batch fails, split it into smaller batches.
    If a single candidate still fails, preserve it rather than discard it.
    """
    try:
        return consolidate_batch(candidates, category)

    except Exception as exc:
        if len(candidates) == 1:
            print(
                f"  Warning: could not consolidate one {category} candidate; "
                f"preserving it. Error: {exc}"
            )
            return candidates

        midpoint = len(candidates) // 2
        print(
            f"  Consolidation batch of {len(candidates)} failed; "
            f"splitting into smaller batches. Error: {exc}"
        )

        left = consolidate_batch_safely(candidates[:midpoint], category)
        right = consolidate_batch_safely(candidates[midpoint:], category)
        return left + right


def consolidate_all(candidates, category):
    print(f"\nConsolidating {category} concepts...")
    print(f"Original candidates: {len(candidates)}")

    if not candidates:
        return []

    current = candidates

    for round_index in range(1, MAX_CONSOLIDATION_ROUNDS + 1):
        next_round = []

        for start in range(0, len(current), CONSOLIDATION_BATCH_SIZE):
            batch = current[start:start + CONSOLIDATION_BATCH_SIZE]
            merged = consolidate_batch_safely(batch, category)
            next_round.extend(merged)

        print(
            f"  Consolidation round {round_index}: "
            f"{len(current)} -> {len(next_round)}"
        )

        if not next_round:
            return []

        # No meaningful reduction: stop to avoid repeatedly sending the same list.
        if len(next_round) >= len(current):
            current = next_round
            break

        current = next_round

        if len(current) <= CONSOLIDATION_BATCH_SIZE:
            # One final pass over the remaining small set.
            current = consolidate_batch_safely(current, category)
            break

    print(f"Final concepts: {len(current)}")
    return current


# =====================================================
# 7. EXPORT JSON
# =====================================================

def export_concepts(concepts, category, filename):
    output = []

    for item in concepts:
        if not isinstance(item, dict):
            continue

        concept = item.get("concept", "")
        definition = item.get("definition", "")

        if not isinstance(concept, str) or not isinstance(definition, str):
            continue

        concept = concept.strip()
        definition = definition.strip()

        if not concept or not definition:
            continue

        output.append({
            "ID": f"{category.upper()}_{len(output) + 1:03d}",
            "Concept": concept,
            "Definition": definition
        })

    output_path = OUTPUT_DIR / filename

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=4)

    print(f"\nSaved: {output_path}")
    print(f"Total concepts: {len(output)}")


# =====================================================
# 8. MAIN
# =====================================================

def main():
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_DIR}")

    if RESIZE_IMAGES and not PIL_AVAILABLE:
        print(
            "WARNING: Pillow is not installed. Images will not be resized. "
            "Install it with: python -m pip install Pillow"
        )

    print("\nSTARTING CONCEPT ACQUISITION")
    print(f"Model: {MODEL}")
    print(f"Context length: {NUM_CTX}")
    print(f"Maximum frames per clip: {MAX_FRAMES_PER_CLIP}")

    motion_candidates, relate_candidates, state = collect_all_candidates()

    print("\n" + "=" * 60)
    print("EXTRACTION SUMMARY")
    print("=" * 60)
    print(f"Motion candidates: {len(motion_candidates)}")
    print(f"Relate candidates: {len(relate_candidates)}")
    print(f"Failed clips: {len(state['failed'])}")

    # Do not silently claim success if every clip failed.
    if not state["completed"]:
        print("\nNo clips completed successfully. Consolidation skipped.")
        print("Check failed_clips.json and the Ollama error messages.")
        return

    final_motion = consolidate_all(motion_candidates, "motion")
    final_relate = consolidate_all(relate_candidates, "relate")

    export_concepts(final_motion, "MOTION", "motion.json")
    export_concepts(final_relate, "RELATE", "relate.json")

    if state["failed"]:
        print(
            "\nWARNING: Some clips failed. "
            "See failed_clips.json; these are not counted as empty predictions."
        )
    else:
        print("\nAll clips completed without extraction errors.")

    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
