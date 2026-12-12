"""Check box restoration, class isolation and vocabulary matching without models."""

from pathlib import Path
from types import SimpleNamespace
import unittest

from object_pipeline.detector import EfficientDetDetector, box_iou, class_nms, tile_boxes
from object_pipeline.matcher import CropMatcher, extract_features, object_prompts


class FakeImage:
    def __init__(self, width=100, height=80):
        self.size = width, height

    def convert(self, mode):
        return self

    def crop(self, box):
        return FakeImage(box[2] - box[0], box[3] - box[1])


class FakeDetector:
    def detect(self, image):
        return SimpleNamespace(detections=[SimpleNamespace(
            categories=[SimpleNamespace(category_name="bottle", display_name=None, score=0.8)],
            bounding_box=SimpleNamespace(origin_x=2, origin_y=3, width=8, height=9),
        )])


class DetectorTests(unittest.TestCase):
    def test_tile_boxes_cover_edges(self):
        boxes = tile_boxes(100, 80, 40)
        self.assertEqual(boxes[0], (0, 0, 40, 40))
        self.assertIn((60, 40, 100, 80), boxes)
        self.assertEqual(tile_boxes(20, 30, 40), [])

    def test_nms_preserves_different_classes(self):
        detections = [
            {"bbox": [0, 0, 10, 10], "detector_label": "bottle", "detector_score": 0.7},
            {"bbox": [0, 0, 10, 10], "detector_label": "cup", "detector_score": 0.8},
            {"bbox": [0, 0, 10, 10], "detector_label": "bottle", "detector_score": 0.6},
        ]
        self.assertEqual(len(class_nms(detections, 0.4)), 2)
        self.assertEqual(box_iou([0, 0, 0, 0], [0, 0, 0, 0]), 0)

    def test_detect_restores_tile_coordinates(self):
        detector = EfficientDetDetector(Path("unused.tflite"), tile_size=40)
        detector._model = FakeDetector()
        detector._np = SimpleNamespace(asarray=lambda value: value, ascontiguousarray=lambda value: value)
        detector._mp = SimpleNamespace(Image=lambda **kwargs: kwargs["data"], ImageFormat=SimpleNamespace(SRGB="RGB"))
        boxes = [item["bbox"] for item in detector.detect(FakeImage())]
        self.assertIn([62.0, 43.0, 70.0, 52.0], boxes)
        self.assertTrue(all(0 <= box[0] < box[2] <= 100 and 0 <= box[1] < box[3] <= 80 for box in boxes))

    def test_context_required_and_parameters_checked(self):
        with self.assertRaises(RuntimeError):
            EfficientDetDetector(Path("unused")).detect(FakeImage())
        for kwargs in ({"threshold": float("nan")}, {"nms_iou": 0}, {"tile_size": -1}):
            with self.assertRaises(ValueError):
                EfficientDetDetector(Path("unused"), **kwargs)

    def test_tiling_rejects_partial_boxes_at_artificial_edges(self):
        class EdgeDetector:
            def detect(self, image):
                return SimpleNamespace(detections=[SimpleNamespace(
                    categories=[SimpleNamespace(category_name="bottle", display_name=None, score=0.8)],
                    bounding_box=SimpleNamespace(origin_x=0, origin_y=0, width=40, height=40),
                )])

        detector = EfficientDetDetector(Path("unused.tflite"), tile_size=40)
        detector._model = EdgeDetector()
        detector._np = SimpleNamespace(asarray=lambda value: value, ascontiguousarray=lambda value: value)
        detector._mp = SimpleNamespace(Image=lambda **kwargs: kwargs["data"], ImageFormat=SimpleNamespace(SRGB="RGB"))
        results = detector.detect(FakeImage())
        # The full-frame box touches real left/top edges and remains valid.
        # Every tile box touches at least one artificial edge and is discarded.
        self.assertEqual([item["bbox"] for item in results], [[0.0, 0.0, 40.0, 40.0]])


class MatcherTests(unittest.TestCase):
    def setUp(self):
        self.candidates = [
            {"concept_id": "O001", "concept": "Bottle", "definition": "A capped container.", "detector_labels": ["bottle"]},
            {"concept_id": "O002", "concept": "Notebook", "definition": "Bound paper.", "detector_labels": ["book"]},
            {"concept_id": "O003", "concept": "Book", "definition": "Printed pages.", "detector_labels": ["book"]},
        ]

    def test_compatibility_does_not_force_unsupported_class(self):
        matcher = CropMatcher(Path("missing-local-model"), self.candidates)
        self.assertEqual(matcher.compatible_indices("bottle"), [0])
        self.assertEqual(matcher.compatible_indices(" BOOK "), [1, 2])
        self.assertEqual(matcher.compatible_indices("person"), [])
        self.assertFalse(matcher.metadata()["model_loaded"])
        self.assertEqual(matcher.match(None, []), [])

    def test_invalid_crop_fails_before_model_load(self):
        matcher = CropMatcher(Path("missing-local-model"), self.candidates)
        with self.assertRaises(ValueError):
            matcher.match(FakeImage(), [{"bbox": [101, 0, 103, 20]}])
        self.assertFalse(matcher.metadata()["model_loaded"])

    def test_duplicate_concept_ids_fail(self):
        with self.assertRaises(ValueError):
            CropMatcher(Path("missing"), [self.candidates[0], self.candidates[0]])

    def test_original_three_object_prompts(self):
        prompts = object_prompts(self.candidates[0])
        self.assertEqual(len(prompts), 3)
        self.assertEqual(prompts[0], "A classroom photo containing Bottle. A capped container.")

    def test_matching_prompt_override_preserves_concept_identity(self):
        custom = {**self.candidates[0], "matching_prompts": [
            "A cropped photo of a plastic water bottle.",
            "A bottle with a narrow neck and screw cap.",
            "Part of a drink bottle, with a cylindrical body and cap.",
        ]}
        matcher = CropMatcher(Path("missing-local-model"), [custom])
        stored = matcher.candidates[0]
        self.assertEqual(object_prompts(stored), tuple(custom["matching_prompts"]))
        self.assertEqual(stored["concept_id"], self.candidates[0]["concept_id"])
        self.assertEqual(stored["definition"], self.candidates[0]["definition"])
        self.assertEqual(matcher.metadata()["matching_prompt_override_ids"], ["O001"])
        self.assertFalse(matcher.metadata()["model_loaded"])

    def test_matching_prompt_override_requires_exactly_three_nonempty_strings(self):
        for invalid in (None, "abc", [], ["one", "two"], ["one", "two", "three", "four"],
                        ["one", " ", "three"], ["one", 2, "three"]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    CropMatcher(Path("missing"), [{**self.candidates[0], "matching_prompts": invalid}])

    def confusion_matcher(self, bottle_enabled=True):
        return CropMatcher(Path("missing-local-model"), [
            {"concept_id": "O001", "concept": "Bottle", "detector_labels": ["bottle"], "enabled_for_tracking": bottle_enabled},
            {"concept_id": "O002", "concept": "Cup", "detector_labels": ["cup"], "enabled_for_tracking": True},
            {"concept_id": "O009", "concept": "Book", "detector_labels": ["book"], "enabled_for_tracking": True},
            {"concept_id": "O005", "concept": "Desk", "detector_labels": ["dining table"], "enabled_for_tracking": False},
            {"concept_id": "O008", "concept": "Pen", "detector_labels": [], "enabled_for_tracking": True},
        ])

    def test_cup_proposal_can_be_corrected_to_visually_winning_bottle(self):
        matcher = self.confusion_matcher()
        result = matcher.classify_scores("cup", [0.40, 0.25, 0.10, 0.05, 0.08])
        self.assertEqual(result["matched_concept_id"], "O001")
        self.assertEqual(result["concept_assignment"], "vlm_confusion_group_correction")
        self.assertEqual(result["association_label"], "O001")
        self.assertEqual(result["raw_compatible_concept_id"], "O002")
        self.assertAlmostEqual(result["raw_compatible_similarity"], 0.25)
        self.assertAlmostEqual(result["clip_similarity"], 0.40)
        self.assertAlmostEqual(result["clip_global_margin"], 0.15)
        self.assertAlmostEqual(result["clip_margin"], 0.15)

    def test_raw_bottle_cup_flips_keep_same_bottle_association_key(self):
        matcher = self.confusion_matcher()
        scores = [0.40, 0.25, 0.10, 0.05, 0.08]
        raw_bottle = matcher.classify_scores("bottle", scores)
        raw_cup = matcher.classify_scores("cup", scores)
        self.assertEqual(raw_bottle["association_label"], raw_cup["association_label"])
        self.assertEqual(raw_bottle["concept_assignment"], "detector_compatible")
        raw_bottle_to_cup = matcher.classify_scores("bottle", [0.25, 0.40, 0.10, 0.05, 0.08])
        self.assertEqual(raw_bottle_to_cup["association_label"], "O002")

    def test_outside_group_concept_cannot_correct_a_cup_proposal(self):
        matcher = self.confusion_matcher()
        for scores in ([0.2, 0.25, 0.60, 0.1, 0.1], [0.2, 0.25, 0.1, 0.60, 0.1],
                       [0.2, 0.25, 0.1, 0.1, 0.60]):
            with self.subTest(scores=scores):
                result = matcher.classify_scores("cup", scores)
                self.assertEqual(result["matched_concept"], "Cup")
                self.assertEqual(result["concept_assignment"], "detector_compatible")
                self.assertLess(result["clip_global_margin"], 0)

    def test_disabled_bottle_cannot_correct_a_cup_proposal(self):
        matcher = self.confusion_matcher(bottle_enabled=False)
        result = matcher.classify_scores("cup", [0.40, 0.25, 0.10, 0.05, 0.08])
        self.assertEqual(result["matched_concept"], "Cup")
        self.assertEqual(result["clip_global_best_concept"], "Bottle")
        self.assertEqual(result["concept_assignment"], "detector_compatible")

    def test_outside_group_proposal_is_not_relabelled_bottle(self):
        matcher = self.confusion_matcher()
        result = matcher.classify_scores("book", [0.60, 0.25, 0.20, 0.05, 0.08])
        self.assertEqual(result["matched_concept"], "Book")
        self.assertEqual(result["concept_assignment"], "detector_compatible")

    def test_tracking_enable_flag_requires_boolean(self):
        with self.assertRaises(ValueError):
            CropMatcher(Path("missing"), [{**self.candidates[0], "enabled_for_tracking": "true"}])

    def test_global_competition_exposes_wrong_detector_label(self):
        matcher = CropMatcher(Path("missing-local-model"), self.candidates)
        # The detector says bottle; the crop is visually much closer to Book.
        result = matcher.classify_scores("bottle", [0.24, 0.30, 0.41])
        self.assertEqual(result["matched_concept_id"], "O001")
        self.assertEqual(result["clip_global_best_concept"], "Book")
        self.assertAlmostEqual(result["clip_global_best_similarity"], 0.41)
        self.assertAlmostEqual(result["clip_global_margin"], -0.17)
        self.assertIsNone(result["clip_margin"])
        self.assertFalse(matcher.metadata()["model_loaded"])

    def test_global_and_compatible_margins_have_distinct_meanings(self):
        matcher = CropMatcher(Path("missing-local-model"), self.candidates)
        result = matcher.classify_scores("book", [0.38, 0.31, 0.40])
        self.assertEqual(result["matched_concept"], "Book")
        self.assertAlmostEqual(result["clip_margin"], 0.09)
        self.assertAlmostEqual(result["clip_global_margin"], 0.02)

    def test_global_evidence_does_not_force_an_unsupported_label(self):
        matcher = CropMatcher(Path("missing-local-model"), self.candidates)
        result = matcher.classify_scores("person", [0.10, 0.20, 0.30])
        self.assertIsNone(result["matched_concept_id"])
        self.assertIsNone(result["clip_global_margin"])
        self.assertEqual(result["clip_global_best_concept_id"], "O003")

    def test_global_margin_is_none_without_a_competing_concept(self):
        matcher = CropMatcher(Path("missing-local-model"), self.candidates[:1])
        result = matcher.classify_scores("bottle", [0.3])
        self.assertEqual(result["clip_global_best_concept_id"], "O001")
        self.assertIsNone(result["clip_global_margin"])

    def test_transformers_output_compatibility(self):
        tensor = SimpleNamespace(ndim=2)
        fake_torch = SimpleNamespace(is_tensor=lambda value: value is tensor)
        self.assertIs(extract_features(tensor, fake_torch, "image"), tensor)
        self.assertIs(extract_features(SimpleNamespace(image_embeds=tensor), fake_torch, "image"), tensor)
        self.assertIs(extract_features(SimpleNamespace(pooler_output=tensor), fake_torch, "image"), tensor)
        self.assertIs(extract_features((None, tensor), fake_torch, "image"), tensor)


if __name__ == "__main__":
    unittest.main()
