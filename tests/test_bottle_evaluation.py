"""Reference matching must count the moving bottle, not a table distractor."""

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "Evaluation" / "evaluate_hand_bottle.py"
SPEC = spec_from_file_location("evaluate_hand_bottle", SCRIPT)
evaluation = module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


class BottleEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reference = {
            "video_id": "drinking/drinking (16)",
            "input_aliases": ["drinking (16)"],
            "reference_type": "manual_approximate_visible_bottle_boxes",
            "image_size": [224, 224],
            "annotations": [{"frame_index": index, "bbox": [20, 30, 50, 80]} for index in range(1, 4)],
            "video_alignment": {"native_frame_offset": 2, "native_frame_stride": 5, "native_fps": 25},
        }

    @staticmethod
    def bottle(identifier="moving", box=None, **extra):
        return {"track_id": identifier, "class": "Bottle", "bbox": box or [20, 30, 50, 80],
                "valid": True, "state": "observed", **extra}

    def write_run(self, name, frames, source_type="frame_folder"):
        directory = self.root / name
        directory.mkdir()
        filename = directory / "frames.jsonl"
        filename.write_text("".join(json.dumps({"frame_index": index, "image_size": [224, 224], "objects": objects}) + "\n"
                                    for index, objects in frames), encoding="utf-8")
        index = directory / "object_tracks.json"
        index.write_text(json.dumps({
            "status": "completed", "clips": [{
                "video_id": "drinking (16)" if source_type == "video" else self.reference["video_id"],
                "source": {"source_type": source_type, "total_source_frames": 88 if source_type == "video" else 3},
                "frames_file": filename.name,
            }],
        }), encoding="utf-8")
        return index

    def test_table_bottle_and_lost_measurements_do_not_match_moving_reference(self):
        index = self.write_run("table", [
            (1, [self.bottle("table", [120, 175, 160, 223])]),
            (2, [self.bottle("lost", None, valid=False, state="lost", bbox=None)]),
            (3, [self.bottle("cup", **{"class": "Cup"})]),
        ])
        result = evaluation.evaluate_index(self.reference, index)
        self.assertEqual(result["evaluated_frames"], 3)
        self.assertEqual(result["matched_frames"], 0)
        self.assertEqual(result["missed_frames"], [1, 2, 3])
        self.assertEqual(result["matched_track_count"], 0)

    def test_native_alignment_and_dense_counts_do_not_inflate_reference_metric(self):
        mapping = {2: "same", 7: "same", 12: "same"}
        index = self.write_run("video", [(index, [self.bottle(mapping.get(index, "not_evaluated"))]) for index in range(88)], "video")
        result = evaluation.evaluate_index(self.reference, index)
        self.assertEqual(result["matched_frames"], 3)
        self.assertEqual(result["evaluated_frames"], 3)
        self.assertEqual([item["source_frame_index"] for item in result["frame_results"]], [2, 7, 12])
        self.assertEqual(result["source_processed_frame_count"], 88)
        self.assertEqual(result["source_frames_outside_reference"], 85)
        self.assertEqual(result["matched_track_ids"], ["same"])
        self.assertFalse(result["dense_source_coverage_evaluated"])

    def test_track_splits_share_and_longest_consecutive_reference_run(self):
        reference = deepcopy(self.reference)
        reference["annotations"].extend([{"frame_index": index, "bbox": [20, 30, 50, 80]} for index in (4, 5)])
        index = self.write_run("split", [
            (1, [self.bottle("first")]), (2, [self.bottle("first")]),
            (3, []), (4, [self.bottle("second")]), (5, [self.bottle("second")]),
        ])
        result = evaluation.evaluate_index(reference, index)
        self.assertEqual(result["matched_frames"], 4)
        self.assertEqual(result["matched_track_count"], 2)
        self.assertEqual(result["longest_consecutive_reference_run"], 2)
        self.assertEqual(result["largest_track_share"], 0.5)
        self.assertEqual(result["largest_track_reference_coverage"], 0.4)
        self.assertEqual(result["reference_frame_coverage"], 0.8)

    def test_missing_source_frames_stay_in_reference_denominator(self):
        index = self.write_run("short", [(1, [self.bottle()])])
        result = evaluation.evaluate_index(self.reference, index)
        self.assertEqual((result["evaluated_frames"], result["matched_frames"]), (3, 1))
        self.assertEqual(result["reference_frames_without_source_observation"], 2)

    def test_iou_boundary_and_casefolded_canonical_class(self):
        index = self.write_run("boundary", [
            (1, [self.bottle(box=[20, 30, 50, 42.5], **{"class": "bOtTlE"})]),
            (2, [self.bottle(box=[20, 30, 50, 42.49])]), (3, []),
        ])
        result = evaluation.evaluate_index(self.reference, index)
        self.assertEqual(result["matched_reference_frames"], [1])
        self.assertEqual(result["frame_results"][0]["best_iou"], 0.25)

    def test_comparison_labels_reference_approximate_and_sources_are_read_only(self):
        reference_path = self.root / "reference.json"
        reference_path.write_text(json.dumps(self.reference), encoding="utf-8")
        baseline = self.write_run("baseline", [(index, []) for index in range(1, 4)])
        improved = self.write_run("improved", [(index, [self.bottle()]) for index in range(1, 4)])
        before = {path: path.read_bytes() for path in (reference_path, baseline, improved)}
        result = evaluation.compare_runs(reference_path, baseline, improved)
        self.assertEqual(result["difference"]["matched_frames"], 3)
        self.assertIn("not official dataset ground truth", result["reference_notice"])
        for path, contents in before.items():
            self.assertEqual(path.read_bytes(), contents)

    def test_invalid_or_ambiguous_reference_sources_fail(self):
        index = self.write_run("invalid", [(1, [])])
        reference = deepcopy(self.reference)
        reference["annotations"].append(reference["annotations"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate reference"):
            evaluation.evaluate_index(reference, index)
        reference = deepcopy(self.reference)
        reference["reference_type"] = "official_ground_truth"
        with self.assertRaisesRegex(ValueError, "reference_type"):
            evaluation.evaluate_index(reference, index)
        payload = json.loads(index.read_text())
        payload["clips"].append(payload["clips"][0])
        index.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "found 2"):
            evaluation.evaluate_index(self.reference, index)


if __name__ == "__main__":
    unittest.main()
