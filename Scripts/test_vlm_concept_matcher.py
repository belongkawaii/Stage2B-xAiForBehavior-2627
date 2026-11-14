"""Regression checks for the candidate-to-CBM activation contract."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import vlm_concept_matcher as matcher


class CandidateTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "candidates.json"

    def load(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8")
        return matcher.load_candidates(self.path)

    def test_short_ids_and_legacy_relation_group_preserve_input_order(self):
        candidates, skipped = self.load({
            "candidates": [
                {"concept_id": "R01", "concept": "Hand near bottle"},
                {"concept_id": "M01", "concept": "Drinking"},
                {"concept_id": "O01", "concept": "Bottle"},
                {"concept_id": "O02", "concept": "Bottle"},
            ],
            "relate": [{"ID": "RELATE_004", "Concept": "Hand on laptop"}],
        })

        self.assertEqual(skipped, 1)
        self.assertEqual(
            [(candidate.candidate_id, candidate.category) for candidate in candidates],
            [("R01", "Relation"), ("O01", "Object"), ("O02", "Object"),
             ("RELATE_004", "Relation")],
        )

    def test_rejects_conflicting_ids_across_categories(self):
        with self.assertRaises(ValueError):
            self.load({
                "object": [{"id": "shared", "concept": "Bottle"}],
                "relation": [{"id": "SHARED", "concept": "Hand near bottle"}],
            })


class ActivationOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from PIL import Image
            from transformers import AutoProcessor, CLIPModel
        except ImportError as error:
            raise unittest.SkipTest(f"VLM dependencies unavailable: {error}") from error
        cls.torch = torch
        cls.Image = Image
        cls.processor_class = AutoProcessor
        cls.model_class = CLIPModel

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.dataset = self.root / "dataset"
        self.candidates = self.root / "candidates.json"
        self.output = self.root / "activations.json"
        self.candidates.write_text(json.dumps([
            {"concept_id": "R01", "concept": "Hand near bottle"},
            {"concept_id": "M01", "concept": "Drinking"},
            {"concept_id": "O01", "concept": "Bottle"},
        ]), encoding="utf-8")

    def write_frame(self, relative_path, pixel=None):
        path = self.dataset / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if pixel is None:
            path.write_bytes(b"corrupt image")
        else:
            self.Image.new("RGB", (1, 1), (pixel, 0, 0)).save(path)

    def run_matcher(self, *extra_args):
        torch = self.torch
        image_embeddings = [(1.0, 0.0), (0.8, 0.6), (0.6, -0.8)]

        def processor(*, images=None, text=None, **options):
            if images is not None:
                return {"pixel_values": torch.tensor([
                    image_embeddings[image.getpixel((0, 0))[0]] for image in images
                ])}
            return {"input_ids": torch.tensor([
                (0.0, 1.0) if "Hand near bottle" in prompt else (1.0, 0.0)
                for prompt in text
            ])}

        model = SimpleNamespace(
            config=SimpleNamespace(_commit_hash="fixture", projection_dim=2),
            to=lambda device: None,
            eval=lambda: None,
            get_text_features=lambda input_ids: input_ids,
            get_image_features=lambda pixel_values: pixel_values,
        )
        args = matcher.build_parser().parse_args([
            "--dataset", str(self.dataset),
            "--candidates", str(self.candidates),
            "--output", str(self.output),
            "--device", "cpu",
            "--no-embedding-cache",
            *extra_args,
        ])
        with (
            patch.object(self.processor_class, "from_pretrained", return_value=processor),
            patch.object(self.model_class, "from_pretrained", return_value=model),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return matcher.run(args)

    def test_all_scores_align_across_clips_with_repeated_folder_names(self):
        self.write_frame("a/shared/frame_1.png", 0)
        self.write_frame("a/shared/frame_2.png", 1)
        self.write_frame("b/shared/frame_1.png", 2)
        self.write_frame("c/broken/frame_1.png")
        self.write_frame("d/outside_limit/frame_1.png", 0)

        self.assertEqual(self.run_matcher("--threshold", "0.95", "--max-clips", "3"), self.output)
        result = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(result["schema_version"], "2.0")
        self.assertEqual(result["motion_candidates_skipped"], 1)
        self.assertEqual(result["dataset"]["clip_count_discovered"], 4)
        self.assertEqual(result["dataset"]["clip_count_selected"], 3)
        self.assertEqual(result["dataset"]["clip_count_scored"], 2)
        self.assertEqual([clip["video_id"] for clip in result["skipped_clips"]], ["c/broken"])

        order = result["concept_order"]
        self.assertEqual(
            [(item["concept_id"], item["concept"], item["category"]) for item in order],
            [("R01", "Hand near bottle", "Relation"), ("O01", "Bottle", "Object")],
        )
        clips = result["clip_results"]
        self.assertEqual([clip["video_id"] for clip in clips], ["a/shared", "b/shared"])
        self.assertEqual([clip["activation_vector"] for clip in clips], [[0.6, 1.0], [-0.8, 0.6]])
        self.assertEqual([len(clip["matches"]) for clip in clips], [1, 0])
        for clip in clips:
            self.assertEqual(clip["video_id"], clip["clip_id"])
            self.assertEqual(
                clip["concept_activations"],
                [
                    {"concept_id": item["concept_id"], "concept": item["concept"], "score": score}
                    for item, score in zip(order, clip["activation_vector"], strict=True)
                ],
            )

    def test_all_unreadable_frames_leave_previous_output_untouched(self):
        self.write_frame("a/broken/frame_1.png")
        self.output.write_text("{}", encoding="utf-8")
        with self.assertRaises((ValueError, RuntimeError)):
            self.run_matcher()
        self.assertEqual(self.output.read_text(encoding="utf-8"), "{}")

    def test_mean_embedding_uses_normalized_clip_vector(self):
        self.write_frame("a/clip/frame_1.png", 0)
        self.write_frame("a/clip/frame_2.png", 1)

        self.run_matcher("--aggregation", "mean-embedding")
        result = json.loads(self.output.read_text(encoding="utf-8"))
        relation_score, object_score = result["clip_results"][0]["activation_vector"]
        self.assertAlmostEqual(relation_score, 1 / math.sqrt(10), places=6)
        self.assertAlmostEqual(object_score, 3 / math.sqrt(10), places=6)


if __name__ == "__main__":
    unittest.main()
