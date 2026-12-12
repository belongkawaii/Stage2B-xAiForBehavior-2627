"""Model-free checks for Grounding DINO token assignment and box geometry."""

from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from object_pipeline.grounded_detector import (
    GroundedDetector, build_caption, caption_token_masks,
    decode_token_predictions, normalised_box_to_pixels,
)


def tokenizer_offsets(caption):
    # Include CLS/SEP and punctuation as separate tokens, as a fast tokenizer does.
    return [(0, 0), *[match.span() for match in re.finditer(r"\w+|\.", caption)], (0, 0)]


class GroundedDetectorTests(unittest.TestCase):
    def test_multiword_masks_exclude_article_period_and_special_tokens(self):
        caption, spans = build_caption((("bottle", "a water bottle"), ("cup", "a cup")))
        self.assertEqual(caption, "a water bottle. a cup.")
        offsets = tokenizer_offsets(caption)
        masks = caption_token_masks(offsets, spans)
        self.assertEqual([caption[slice(*offsets[index])] for index in masks["bottle"]], ["water", "bottle"])
        self.assertEqual([caption[slice(*offsets[index])] for index in masks["cup"]], ["cup"])
        used = set(index for indices in masks.values() for index in indices)
        self.assertTrue(all(offsets[index] != (0, 0) and caption[slice(*offsets[index])] not in {"a", "."} for index in used))

    def test_wordpiece_offsets_remain_inside_the_correct_semantic_span(self):
        caption, spans = build_caption((("cell phone", "a smartphone"),))
        offsets = [(0, 0), (0, 1), (2, 7), (7, 12), (12, 13), (0, 0)]
        self.assertEqual(caption_token_masks(offsets, spans), {"cell phone": [2, 3]})

    def test_high_articles_cannot_turn_a_bottle_query_into_cup(self):
        queries = (("bottle", "a water bottle"), ("cup", "a cup"))
        caption, spans = build_caption(queries)
        offsets = tokenizer_offsets(caption)
        masks = caption_token_masks(offsets, spans)
        scores = [0.99] * len(offsets)
        for index in masks["bottle"]:
            scores[index] = 0.65
        for index in masks["cup"]:
            scores[index] = 0.12
        result = decode_token_predictions([scores], [[0.5, 0.5, 0.2, 0.4]], masks, 200, 100, 0.2, queries)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["detector_label"], "bottle")
        self.assertEqual(result[0]["detector_score"], 0.65)
        self.assertEqual(result[0]["grounding_prompt"], "a water bottle")
        self.assertEqual(result[0]["bbox"], [80.0, 30.0, 120.0, 70.0])

    def test_normalized_boxes_restore_pixels_clip_edges_and_reject_empty(self):
        self.assertEqual(normalised_box_to_pixels([0.5, 0.5, 1.2, 1.2], 100, 80), [0.0, 0.0, 100.0, 80.0])
        self.assertIsNone(normalised_box_to_pixels([0.5, 0.5, 0, 1], 100, 80))
        self.assertIsNone(normalised_box_to_pixels([float("nan"), 0.5, 0.2, 0.2], 100, 80))

    def test_missing_or_incomplete_snapshot_fails_before_model_import(self):
        with patch.dict("sys.modules", {"transformers": None}):
            with self.assertRaises(FileNotFoundError):
                with GroundedDetector(Path("missing-local-snapshot")):
                    pass
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(FileNotFoundError, "never downloads"):
                    with GroundedDetector(Path(directory)):
                        pass

    def test_metadata_reports_canonical_object_labels_without_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("config.json", "preprocessor_config.json", "tokenizer.json", "model.safetensors"):
                (root / name).write_bytes(b"fixture")
            detector = GroundedDetector(root, imgsz=640)
            metadata = detector.metadata()
            self.assertEqual(metadata["label_count"], 9)
            self.assertIn("cell phone", metadata["supported_detector_labels"])
            self.assertIn("pen", metadata["supported_detector_labels"])
            self.assertIn("notebook", metadata["supported_detector_labels"])
            self.assertTrue(metadata["local_files_only"])
            self.assertEqual(metadata["longest_edge"], 1066)
            self.assertIsNone(detector._model)

    def test_missing_token_support_and_truncated_logits_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, "no semantic tokens"):
            caption_token_masks([(0, 0)], {"bottle": (2, 8)})
        with self.assertRaisesRegex(ValueError, "semantic token indices"):
            decode_token_predictions([[0.5]], [[0.5, 0.5, 0.2, 0.2]], {"bottle": [1]}, 100, 100, 0.2)

    def test_context_and_valid_parameters_are_required(self):
        with self.assertRaises(RuntimeError):
            GroundedDetector(Path("missing")).detect(None)
        for kwargs in ({"threshold": float("nan")}, {"nms_iou": 0}, {"tile_size": -1}, {"imgsz": 16}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    GroundedDetector(Path("missing"), **kwargs)


if __name__ == "__main__":
    unittest.main()
