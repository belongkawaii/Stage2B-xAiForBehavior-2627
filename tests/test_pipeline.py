"""Exercise Object-only export and CLI boundaries using injected RGB detections."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from object_pipeline.candidates import detector_coverage, load_candidates, select_tracking_candidates
from object_pipeline.pipeline import deduplicate_verified, public_record, run_pipeline, select_inputs
from run_objects import build_parser, main


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class FakeDetector:
    """Three-frame measurements include a temporary missed bottle and a person."""

    def __init__(self, *args, **kwargs):
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def metadata(self):
        return {"model": "injected-test-detector", "supported_detector_labels": ["bottle", "laptop", "tv", "person", "chair", "dining table"]}

    def detect(self, image):
        index = image.getpixel((0, 0))[0]
        objects = [
            {"bbox": [8 + index * 2, 10, 28 + index * 2, 30], "detector_label": "laptop", "detector_score": 0.9},
            {"bbox": [20, 35, 50, 60], "detector_label": "tv", "detector_score": 0.7},
            {"bbox": [0, 0, 96, 64], "detector_label": "person", "detector_score": 0.99},
            {"bbox": [5, 20, 70, 60], "detector_label": "dining table", "detector_score": 0.95},
            {"bbox": [70, 20, 90, 60], "detector_label": "chair", "detector_score": 0.95},
        ]
        if index != 2:
            objects.append({"bbox": [59 + index, 10, 79 + index, 30], "detector_label": "bottle", "detector_score": 0.8})
        return objects


class FakeMatcher:
    def __init__(self, model_path, candidates, **kwargs):
        self.candidates = candidates
        self.observed_labels = []

    def metadata(self):
        return {"model": "injected-test-matcher", "score_type": "cosine_similarity",
                "vocabulary": [item["concept"] for item in self.candidates], "observed_labels": self.observed_labels}

    def match(self, image, detections):
        result = []
        appearances = {"bottle": [1, 0, 0], "laptop": [0, 1, 0], "tv": [0, 0, 1]}
        for detection in detections:
            self.observed_labels.append(detection["detector_label"])
            candidate = next((item for item in self.candidates if detection["detector_label"] in item["detector_labels"]), None)
            result.append({
                **deepcopy(detection),
                "matched_concept_id": candidate["concept_id"] if candidate else None,
                "matched_concept": candidate["concept"] if candidate else None,
                "clip_similarity": 0.75 if candidate else None,
                "clip_margin": 0.2 if candidate else None,
                "clip_global_best_concept_id": candidate["concept_id"] if candidate else None,
                "clip_global_best_concept": candidate["concept"] if candidate else None,
                "clip_global_best_similarity": 0.75 if candidate else None,
                "clip_global_margin": 0.1 if candidate else None,
                "appearance": appearances[detection["detector_label"]],
            })
        return result


class MissingSubjectDetector(FakeDetector):
    def detect(self, image):
        detections = super().detect(image)
        return [item for item in detections if item["detector_label"] != "person" or image.getpixel((0, 0))[0] == 1]


class FrontWorkspaceDetector(FakeDetector):
    def detect(self, image):
        return [
            {"bbox": [20, 0, 76, 64], "detector_label": "person", "detector_score": 0.95},
            {"bbox": [0, 0, 10, 20], "detector_label": "person", "detector_score": 0.99},
            {"bbox": [35, 30, 55, 50], "detector_label": "laptop", "detector_score": 0.9},
            {"bbox": [0, 0, 8, 8], "detector_label": "bottle", "detector_score": 0.9},
        ]


class RejectingMatcher(FakeMatcher):
    def match(self, image, detections):
        records = super().match(image, detections)
        for record in records:
            record.update(clip_global_best_concept_id="C04", clip_global_best_concept="Desk",
                          clip_global_best_similarity=0.85, clip_global_margin=-0.1)
        return records


class RejectAfterFirstMatcher(RejectingMatcher):
    def match(self, image, detections):
        if image.getpixel((0, 0))[0] == 1:
            return FakeMatcher.match(self, image, detections)
        return super().match(image, detections)


class CloseInactiveWinnerMatcher(FakeMatcher):
    winner_id = "C04"
    winner_name = "Desk"

    def match(self, image, detections):
        records = super().match(image, detections)
        for record in records:
            record.update(clip_global_best_concept_id=self.winner_id, clip_global_best_concept=self.winner_name,
                          clip_global_best_similarity=0.76, clip_global_margin=-0.01)
        return records


class CloseUnselectedWinnerMatcher(CloseInactiveWinnerMatcher):
    winner_id = "C02"
    winner_name = "Laptop"


class VerifiedSuppressionTests(unittest.TestCase):
    def measurement(self, bbox, concept="C01", score=0.8, similarity=0.4):
        return {"bbox": bbox, "accepted_concept_id": concept,
                "detector_score": score, "clip_similarity": similarity}

    def test_nested_partial_same_concept_is_suppressed_despite_low_iou(self):
        whole = self.measurement([10, 10, 50, 90], score=0.9)
        partial = self.measurement([20, 20, 30, 40], score=0.7)
        originals = deepcopy([whole, partial])
        kept, removed = deduplicate_verified([partial, whole], 0.4)
        self.assertEqual(removed, 1)
        self.assertEqual(kept, [whole])
        self.assertIs(kept[0], whole)
        self.assertEqual([whole, partial], originals)

    def test_containment_preserves_different_accepted_concepts(self):
        whole = self.measurement([10, 10, 50, 90], concept="C01", score=0.9)
        other = self.measurement([20, 20, 30, 40], concept="C02", score=0.7)
        kept, removed = deduplicate_verified([other, whole], 0.4)
        self.assertEqual(removed, 0)
        self.assertEqual(kept, [whole, other])

    def test_adjacent_same_concept_objects_are_preserved(self):
        left = self.measurement([10, 10, 30, 40], score=0.9)
        right = self.measurement([29, 10, 49, 40], score=0.8)
        kept, removed = deduplicate_verified([left, right], 0.4)
        self.assertEqual(removed, 0)
        self.assertEqual(kept, [left, right])

    def test_retained_measurement_uses_score_then_clip_without_box_fusion(self):
        weaker = self.measurement([10, 10, 50, 90], score=0.9, similarity=0.3)
        stronger = self.measurement([20, 20, 30, 40], score=0.9, similarity=0.5)
        kept, removed = deduplicate_verified([weaker, stronger], 0.4)
        self.assertEqual((kept, removed), ([stronger], 1))
        self.assertIs(kept[0], stronger)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.sandbox = self.root / "sandbox"
        self.sandbox.mkdir()
        self.dataset = self.root / "dataset"
        self.clip = self.dataset / "action" / "clip"
        self.clip.mkdir(parents=True)
        for index in range(1, 4):
            Image.new("RGB", (96, 64), (index, 0, 0)).save(self.clip / f"frame_{index}.png")
        self.object_model = self.root / "fake.tflite"
        self.object_model.write_bytes(b"injected detector")
        self.clip_model = self.root / "clip_model"
        self.clip_model.mkdir()
        self.candidates_path = self.root / "candidates.json"
        self.candidate_payload = {"Object": [
            {"ID": "C01", "Concept": "Bottle", "Definition": "A bottle", "detector_labels": ["bottle"]},
            {"ID": "C02", "Concept": "Laptop", "Definition": "A laptop", "detector_labels": ["laptop"]},
            {"ID": "C03", "Concept": "Pen", "Definition": "A pen", "detector_labels": []},
            {"ID": "C04", "Concept": "Desk", "Definition": "A desk", "detector_labels": ["dining table"], "enabled_for_tracking": False},
            {"ID": "C05", "Concept": "Chair", "Definition": "A chair", "detector_labels": ["chair"], "enabled_for_tracking": False},
        ]}
        self.candidates_path.write_text(json.dumps(self.candidate_payload), encoding="utf-8")

    def args(self, extra=(), *, selection=None):
        arguments = [
            *(selection if selection is not None else ["--clip", str(self.clip)]),
            "--dataset", str(self.dataset), "--output", str(self.sandbox / "run"),
            "--candidates", str(self.candidates_path), "--object-model", str(self.object_model),
            "--clip-model", str(self.clip_model), *extra,
        ]
        args = build_parser().parse_args(arguments)
        args.sandbox_root = self.sandbox
        return args

    def run_injected(self, args, *, detector=FakeDetector, matcher=FakeMatcher):
        with redirect_stdout(io.StringIO()):
            return run_pipeline(args, detector_factory=detector, matcher_factory=matcher)

    def frames(self, args, index):
        path = args.output / index["clips"][0]["frames_file"]
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def assert_no_inference_fields(self, value):
        forbidden = {"relations", "relation_vector", "bodypart_graph", "body_parts", "pose", "appearance", "motion_context"}
        if isinstance(value, dict):
            self.assertFalse(forbidden.intersection(value))
            for child in value.values():
                self.assert_no_inference_fields(child)
        elif isinstance(value, list):
            for child in value:
                self.assert_no_inference_fields(child)

    def test_full_export_preserves_boxes_timing_tracks_and_lost_evidence(self):
        args = self.args(["--fps", "10", "--preview"])
        index_path = self.run_injected(args)
        index = read_json(index_path)
        manifest = read_json(args.output / "run_manifest.json")
        self.assertEqual(index["status"], "completed")
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(manifest["completed_source_count"], 1)
        self.assertEqual(manifest["matcher"]["model"], "injected-test-matcher")
        self.assertEqual(index["bbox_format"], "xyxy")
        self.assertEqual(index["coordinate_space"], "original_image_pixels")
        clip = index["clips"][0]
        self.assertEqual(clip["video_id"], "action/clip")
        self.assertEqual((clip["frame_count"], clip["track_count"]), (3, 2))
        self.assertEqual((clip["observed_object_count"], clip["lost_object_count"]), (5, 1))
        self.assertTrue((args.output / clip["preview_file"]).is_file())
        frames = [json.loads(line) for line in (args.output / clip["frames_file"]).read_text(encoding="utf-8").splitlines()]
        self.assertEqual([frame["frame_index"] for frame in frames], [1, 2, 3])
        self.assertEqual([frame["timestamp_seconds"] for frame in frames], [0.0, 0.1, 0.2])
        first = {item["class"]: item for item in frames[0]["objects"]}
        self.assertEqual(set(first), {"Bottle", "Laptop"})
        self.assertEqual(first["Laptop"]["detector_label"], "laptop")
        self.assertEqual(first["Laptop"]["bbox"], [10, 10, 30, 30])
        self.assertEqual(first["Laptop"]["bbox_normalized"], [10 / 96, 10 / 64, 30 / 96, 30 / 64])
        missing = next(item for item in frames[1]["objects"] if item["class"] == "Bottle")
        self.assertFalse(missing["valid"])
        self.assertEqual(missing["state"], "lost")
        self.assertIsNone(missing["bbox"])
        self.assertIsNone(missing["bbox_normalized"])
        self.assertIsNone(missing["detector_score"])
        self.assertIsNone(missing["clip_similarity"])
        self.assertEqual(missing["last_observed_bbox"], first["Bottle"]["bbox"])
        self.assertEqual(missing["concept_match_status"], "not_observed")
        for item in frames[2]["objects"]:
            self.assertEqual(item["track_id"], first[item["class"]]["track_id"])
            self.assertEqual(item["concept_match_status"], "matched")
        summaries = read_json(args.output / clip["tracks_file"])["tracks"]
        self.assertEqual(len(summaries), 2)
        bottle = next(item for item in summaries if item["class"] == "Bottle")
        self.assertEqual(bottle["observed_count"], 2)
        self.assertEqual(bottle["gaps"], [{"start_frame": 2, "end_frame": 2, "lost_observations": 1}])
        coverage = read_json(args.output / "detector_coverage.json")
        self.assertEqual(coverage["unsupported_concepts"], ["Pen"])
        self.assertEqual(set(manifest["matcher"]["vocabulary"]), {"Bottle", "Laptop", "Pen", "Desk", "Chair"})
        self.assertEqual(set(manifest["tracking_policy"]["excluded_concepts"]), {"Desk", "Chair"})
        self.assertEqual({item["concept"] for item in index["object_order"]}, {"Bottle", "Laptop", "Pen"})
        self.assertEqual(clip["filter_rejection_counts"]["not_important_concept"], 9)
        self.assertTrue(all(frame["subject"]["valid"] for frame in frames))
        for payload in (index, frames, summaries):
            self.assert_no_inference_fields(payload)
        self.assertFalse((args.output / "clips" / "0001" / "frames.jsonl.partial").exists())

    def test_only_important_objects_are_seen_by_matcher_and_tracker(self):
        args = self.args(["--max-frames", "1"])
        index = read_json(self.run_injected(args))
        frame = self.frames(args, index)[0]
        objects = {item["class"]: item for item in frame["objects"]}
        self.assertEqual(set(objects), {"Laptop", "Bottle"})
        manifest = read_json(args.output / "run_manifest.json")
        self.assertEqual(set(manifest["matcher"]["observed_labels"]), {"laptop", "bottle"})
        self.assertIsNone(frame["timestamp_seconds"])

    def test_include_concept_restricts_tracks_but_keeps_global_distractors(self):
        args = self.args(["--include-concept", "bOtTlE", "--include-concept", "c01"])
        index = read_json(self.run_injected(args))
        self.assertEqual([item["concept"] for item in index["object_order"]], ["Bottle"])
        self.assertEqual(index["clips"][0]["track_count"], 1)
        for frame in self.frames(args, index):
            self.assertTrue(all(item["class"] == "Bottle" for item in frame["objects"]))
        manifest = read_json(args.output / "run_manifest.json")
        self.assertIn("Desk", manifest["matcher"]["vocabulary"])
        self.assertIn("Laptop", manifest["matcher"]["vocabulary"])
        self.assertEqual(set(manifest["matcher"]["observed_labels"]), {"bottle"})

    def test_disabled_and_unknown_concept_requests_fail_before_output_creation(self):
        for name in ("Desk", "c04", "Chair", "C05", "unknown"):
            with self.subTest(name=name):
                args = self.args(["--include-concept", name])
                with self.assertRaisesRegex(ValueError, "disabled|Unknown"):
                    self.run_injected(args)
                self.assertFalse(args.output.exists())

    def test_front_region_excludes_background_objects_before_matching(self):
        args = self.args(["--max-frames", "1"])
        index = read_json(self.run_injected(args, detector=FrontWorkspaceDetector))
        frame = self.frames(args, index)[0]
        self.assertEqual([item["class"] for item in frame["objects"]], ["Laptop"])
        self.assertEqual(frame["subject"]["bbox"], [20, 0, 76, 64])
        self.assertGreater(sum(frame["filter_rejection_counts"].values()), 0)
        manifest = read_json(args.output / "run_manifest.json")
        self.assertEqual(manifest["matcher"]["observed_labels"], ["laptop"])

    def test_missing_subject_produces_lost_records_without_new_measurements(self):
        args = self.args()
        index = read_json(self.run_injected(args, detector=MissingSubjectDetector))
        frames = self.frames(args, index)
        original_ids = {item["track_id"] for item in frames[0]["objects"]}
        self.assertEqual(len(original_ids), 2)
        for frame in frames[1:]:
            self.assertFalse(frame["subject"]["valid"])
            self.assertEqual({item["track_id"] for item in frame["objects"]}, original_ids)
            self.assertTrue(all(not item["valid"] and item["bbox"] is None for item in frame["objects"]))
        self.assertEqual(index["clips"][0]["observed_object_count"], 2)
        self.assertEqual(index["clips"][0]["track_count"], 2)

    def test_global_clip_rejections_never_receive_track_ids(self):
        args = self.args()
        index = read_json(self.run_injected(args, matcher=RejectingMatcher))
        self.assertTrue(all(not frame["objects"] for frame in self.frames(args, index)))
        self.assertEqual(index["clips"][0]["track_count"], 0)
        self.assertEqual(index["clips"][0]["filter_rejection_counts"]["other_concept_better"], 5)
        self.assertEqual(read_json(args.output / index["clips"][0]["tracks_file"])["tracks"], [])

    def test_close_disabled_or_unselected_global_winner_never_receives_track_ids(self):
        for name, matcher, options, rejection_count in (
            ("disabled", CloseInactiveWinnerMatcher, [], 5),
            ("unselected", CloseUnselectedWinnerMatcher, ["--include-concept", "Bottle"], 2),
        ):
            with self.subTest(global_winner=name):
                args = self.args(options)
                args.output = self.sandbox / name
                self.assertEqual(args.min_global_margin, -0.02)
                index = read_json(self.run_injected(args, matcher=matcher))
                self.assertTrue(all(not frame["objects"] for frame in self.frames(args, index)))
                clip = index["clips"][0]
                self.assertEqual(clip["track_count"], 0)
                self.assertEqual(clip["filter_rejection_counts"]["inactive_visual_concept"], rejection_count)
                self.assertNotIn("other_concept_better", clip["filter_rejection_counts"])
                self.assertEqual(read_json(args.output / clip["tracks_file"])["tracks"], [])

    def test_later_clip_rejection_is_lost_evidence_not_an_observed_object(self):
        args = self.args()
        index = read_json(self.run_injected(args, matcher=RejectAfterFirstMatcher))
        frames = self.frames(args, index)
        self.assertEqual(len(frames[0]["objects"]), 2)
        for frame in frames[1:]:
            self.assertTrue(all(item["state"] == "lost" and item["bbox"] is None for item in frame["objects"]))
        self.assertEqual(index["clips"][0]["observed_object_count"], 2)

    def test_existing_output_is_not_modified(self):
        args = self.args()
        args.output.mkdir()
        sentinel = args.output / "keep.txt"
        sentinel.write_text("existing result", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "new subdirectory"):
            self.run_injected(args)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "existing result")
        self.assertEqual(list(args.output.iterdir()), [sentinel])

    def test_output_outside_sandbox_is_rejected(self):
        args = self.args()
        args.output = self.root / "outside"
        with self.assertRaisesRegex(ValueError, "new subdirectory"):
            self.run_injected(args)
        self.assertFalse(args.output.exists())

    def test_duplicate_ids_and_dataset_traversal_are_rejected(self):
        duplicate = self.args(selection=["--video-id", "action/clip", "--video-id", "action/clip"])
        with self.assertRaisesRegex(ValueError, "unique"):
            select_inputs(duplicate)
        outside = self.root / "outside"
        outside.mkdir()
        traversal = self.args(selection=["--video-id", "../outside"])
        with self.assertRaisesRegex(ValueError, "inside --dataset"):
            select_inputs(traversal)
        for parent in ("a", "b"):
            (self.root / parent).mkdir()
            (self.root / parent / "same.mp4").write_bytes(b"placeholder")
        collision = self.args(selection=["--video", str(self.root / "a" / "same.mp4"), "--video", str(self.root / "b" / "same.mp4")])
        with self.assertRaisesRegex(ValueError, "unique"):
            select_inputs(collision)

    def test_failed_later_source_marks_index_and_manifest_failed(self):
        bad = self.dataset / "action" / "bad"
        bad.mkdir()
        (bad / "frame_1.jpg").write_bytes(b"corrupt image")
        args = self.args(selection=["--clip", str(self.clip), "--clip", str(bad)])
        with self.assertRaisesRegex(ValueError, "Cannot decode"):
            self.run_injected(args)
        manifest = read_json(args.output / "run_manifest.json")
        index = read_json(args.output / "object_tracks.json")
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["completed_source_count"], 1)
        self.assertIn("Cannot decode", manifest["error"])
        self.assertEqual(index["status"], "failed")
        self.assertEqual(len(index["clips"]), 1)

    def test_annotated_video_requires_known_fps(self):
        args = self.args(["--annotated-video"])
        with self.assertRaisesRegex(ValueError, "needs known FPS"):
            self.run_injected(args)
        self.assertEqual(read_json(args.output / "run_manifest.json")["status"], "failed")

    def test_cutoff_does_not_change_detector_class_or_turn_similarity_into_confidence(self):
        args = self.args(["--min-clip-similarity", "0.8"])
        observed = {
            "bbox": [10, 10, 30, 30], "detector_label": "laptop", "detector_score": 0.9,
            "matched_concept_id": "C02", "matched_concept": "Laptop", "clip_similarity": 0.75,
            "clip_margin": 0.1, "appearance": [1, 0], "valid": True,
        }
        record = public_record(observed, 96, 64, args)
        self.assertEqual(record["concept_match_status"], "below_similarity_cutoff")
        self.assertIsNone(record["accepted_concept_id"])
        self.assertEqual(record["class"], "Laptop")
        self.assertEqual(record["detector_label"], "laptop")
        self.assertEqual(record["detector_score"], 0.9)
        self.assertEqual(record["clip_similarity"], 0.75)
        self.assertNotIn("appearance", record)

    def test_candidates_reject_other_branches_and_duplicate_object_ids(self):
        for payload in (
            {**self.candidate_payload, "Relation": []},
            {"Object": [self.candidate_payload["Object"][0]] * 2},
            {"Object": []},
            {"Object": [{**self.candidate_payload["Object"][0], "enabled_for_tracking": "false"}]},
        ):
            with self.subTest(payload=payload):
                self.candidates_path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_candidates(self.candidates_path)
        normalized = [{"concept_id": "C01", "concept": "Desk", "detector_labels": ["dining table"]}]
        coverage = detector_coverage(normalized, ["bottle"])
        self.assertEqual(coverage["unsupported_concepts"], ["Desk"])
        self.assertEqual(coverage["objects"][0]["unknown_detector_labels"], ["dining table"])
        loaded = load_candidates(Path(__file__).resolve().parents[1] / "Concepts" / "object_candidates.json")
        self.assertNotIn("Desk", {candidate["concept"] for candidate in select_tracking_candidates(loaded)})
        self.assertNotIn("Chair", {candidate["concept"] for candidate in select_tracking_candidates(loaded)})

    def test_matching_prompts_require_exactly_three_nonempty_strings(self):
        candidate = self.candidate_payload["Object"][0]
        prompts = ["A close-up of a bottle.", "A plastic bottle in an RGB crop.", "A bottle with a cap."]
        self.candidates_path.write_text(json.dumps({"Object": [{**candidate, "matching_prompts": prompts}]}), encoding="utf-8")
        self.assertEqual(load_candidates(self.candidates_path)[0]["matching_prompts"], prompts)
        for invalid in ("a single string", prompts[:2], [*prompts, "fourth"], ["one", " ", "three"], ["one", 2, "three"]):
            with self.subTest(prompts=invalid):
                payload = {"Object": [{**candidate, "matching_prompts": invalid}]}
                self.candidates_path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "exactly three nonempty strings"):
                    load_candidates(self.candidates_path)

    def test_cli_rejects_invalid_values_before_running_models(self):
        for options in (["--stride", "0"], ["--fps", "nan"], ["--max-age", "0"],
                        ["--min-clip-similarity", "2"], ["--detection-threshold", "0"],
                        ["--scope", "all"], ["--front-overlap", "0"],
                        ["--subject-box", "0.9", "0", "0.1", "1"]):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), patch("run_objects.ROOT", self.sandbox), patch("run_objects.run_pipeline") as run:
                with self.assertRaises(SystemExit) as stopped:
                    main(["--clip", str(self.clip), "--output", str(self.sandbox / "cli"), *options])
                self.assertEqual(stopped.exception.code, 2)
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
