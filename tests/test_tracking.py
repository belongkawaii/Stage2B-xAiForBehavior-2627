"""Meaningful object-instance identity and missing-observation checks."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from object_pipeline.tracking import ObjectTracker


def detection(x=10, label="bottle", appearance=None, **extra):
    item = {"bbox": [x, 10, x + 10, 30], "detector_label": label, "detector_score": 0.9, **extra}
    if appearance is not None:
        item["appearance"] = appearance
    return item


class ObjectTrackerTests(unittest.TestCase):
    size = (200, 100)

    def test_same_class_order_and_crossing_use_instance_appearance(self):
        tracker = ObjectTracker()
        paths = [
            [detection(50, appearance=[0, 1], marker="B"), detection(10, appearance=[1, 0], marker="A")],
            [detection(20, appearance=[1, 0], marker="A"), detection(40, appearance=[0, 1], marker="B")],
            [detection(30, appearance=[0, 1], marker="B"), detection(30, appearance=[1, 0], marker="A")],
            [detection(20, appearance=[0, 1], marker="B"), detection(40, appearance=[1, 0], marker="A")],
        ]
        for frame, objects in enumerate(paths):
            records = tracker.update(objects, frame, self.size)
            self.assertEqual({record["marker"]: record["track_id"] for record in records}, {"A": "O001", "B": "O002"})
            self.assertTrue(all(record["valid"] for record in records))
            self.assertTrue(all("appearance" not in record for record in records))
        self.assertEqual([item["observed_count"] for item in tracker.finalize()], [4, 4])

    def test_initial_ids_and_assignments_are_deterministic_on_reordering(self):
        left, right = ObjectTracker(), ObjectTracker()
        a, b = detection(10), detection(70)
        self.assertEqual(left.update([a, b], 0, self.size), right.update([b, a], 0, self.size))
        a, b = detection(12), detection(68)
        self.assertEqual(left.update([b, a], 1, self.size), right.update([a, b], 1, self.size))

    def test_temporary_missing_has_no_fabricated_measured_box(self):
        tracker = ObjectTracker(max_age=3)
        tracker.update([detection(10, clip_similarity=0.8, margin=0.2)], 10, self.size)
        tracker.update([detection(12)], 11, self.size)
        missing = tracker.update([], 12, self.size)
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0]["track_id"], "O001")
        self.assertEqual(missing[0]["state"], "lost")
        self.assertFalse(missing[0]["valid"])
        self.assertIsNone(missing[0]["bbox"])
        self.assertIsNone(missing[0]["detector_score"])
        self.assertEqual(missing[0]["last_observed_bbox"], [12, 10, 22, 30])
        self.assertEqual(missing[0]["last_seen_frame"], 11)
        observed = tracker.update([detection(16)], 13, self.size)
        self.assertEqual(observed[0]["track_id"], "O001")
        self.assertEqual(observed[0]["state"], "observed")
        summary = tracker.finalize()[0]
        self.assertEqual(summary["gaps"], [{"start_frame": 12, "end_frame": 12, "lost_observations": 1}])
        self.assertEqual(summary["observed_count"], 3)

    def test_lost_scores_are_not_reused_as_current_measurements(self):
        tracker = ObjectTracker()
        tracker.update([detection(10, clip_similarity=0.8, clip_margin=0.2)], 0, self.size)
        record = tracker.update([], 1, self.size)[0]
        self.assertIsNone(record["clip_similarity"])
        self.assertIsNone(record["clip_margin"])

    def test_summary_separates_rejected_raw_match_from_accepted_concept(self):
        tracker = ObjectTracker()
        tracker.update([detection(
            matched_concept_id="OBJ_BOTTLE", matched_concept="Bottle",
            concept_match_status="below_similarity_cutoff", accepted_concept_id=None,
            clip_similarity=0.1,
        )], 0, self.size)
        summary = tracker.finalize()[0]
        self.assertEqual(summary["matched_concept_id"], "OBJ_BOTTLE")
        self.assertEqual(summary["matched_concept"], "Bottle")
        self.assertEqual(summary["concept_match_status"], "below_similarity_cutoff")
        self.assertIsNone(summary["accepted_concept_id"])

    def test_lost_acceptance_is_explicitly_historical(self):
        tracker = ObjectTracker()
        tracker.update([detection(
            matched_concept_id="OBJ_BOTTLE", matched_concept="Bottle",
            concept_match_status="matched", accepted_concept_id="OBJ_BOTTLE",
        )], 0, self.size)
        record = tracker.update([], 1, self.size)[0]
        self.assertEqual(record["concept_match_status"], "not_observed")
        self.assertIsNone(record["accepted_concept_id"])
        self.assertEqual(record["last_concept_match_status"], "matched")
        self.assertEqual(record["last_accepted_concept_id"], "OBJ_BOTTLE")
        summary = tracker.finalize()[0]
        self.assertEqual(summary["accepted_concept_id"], "OBJ_BOTTLE")
        self.assertEqual(summary["concept_match_status"], "matched")

    def test_legacy_concept_name_alias_is_preserved_canonically(self):
        tracker = ObjectTracker()
        tracker.update([detection(matched_concept_name="Bottle")], 0, self.size)
        self.assertEqual(tracker.finalize()[0]["matched_concept"], "Bottle")

    def test_expiration_uses_source_frames_and_never_recycles_id(self):
        tracker = ObjectTracker(max_age=3)
        tracker.update([detection()], 0, self.size)
        records = tracker.update([detection()], 4, self.size)
        self.assertEqual([record["track_id"] for record in records], ["O002"])
        summaries = tracker.finalize()
        self.assertEqual(summaries[0]["termination_reason"], "max_age_exceeded")
        self.assertEqual(summaries[0]["end_frame"], 0)
        self.assertEqual(summaries[1]["termination_reason"], "end_of_stream")

    def test_age_boundary_is_inclusive(self):
        tracker = ObjectTracker(max_age=3)
        tracker.update([detection()], 0, self.size)
        self.assertEqual(tracker.update([detection()], 3, self.size)[0]["track_id"], "O001")

    def test_gap_reacquisition_can_use_last_measured_box_after_velocity_overshoot(self):
        tracker = ObjectTracker(max_age=12)
        identity = {"accepted_concept_id": "OBJECT_BOTTLE", "matched_concept": "Bottle"}
        tracker.update([detection(10, appearance=[1, 0], **identity)], 0, self.size)
        tracker.update([detection(20, appearance=[1, 0], **identity)], 1, self.size)
        for frame in range(2, 10):
            lost = tracker.update([], frame, self.size)
            self.assertEqual(lost[0]["track_id"], "O001")
            self.assertIsNone(lost[0]["bbox"])
            self.assertFalse(lost[0]["valid"])
        records = tracker.update([detection(22, appearance=[1, 0], **identity)], 10, self.size)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["track_id"], "O001")
        self.assertTrue(records[0]["valid"])
        self.assertEqual(records[0]["bbox"], [22, 10, 32, 30])
        summary = tracker.finalize()[0]
        self.assertEqual(summary["observed_count"], 3)
        self.assertEqual(summary["gaps"], [{"start_frame": 2, "end_frame": 9, "lost_observations": 8}])

    def test_gap_geometry_fallback_does_not_bypass_identity_or_appearance_gates(self):
        for changed_identity, changed_appearance in ((True, False), (False, True)):
            with self.subTest(changed_identity=changed_identity, changed_appearance=changed_appearance):
                tracker = ObjectTracker(max_age=12)
                identity = {"accepted_concept_id": "OBJECT_BOTTLE", "matched_concept": "Bottle"}
                tracker.update([detection(10, appearance=[1, 0], **identity)], 0, self.size)
                tracker.update([detection(20, appearance=[1, 0], **identity)], 1, self.size)
                tracker.update([], 2, self.size)
                fresh = detection(
                    22, label="cup" if changed_identity else "bottle",
                    appearance=[0, 1] if changed_appearance else [1, 0],
                    accepted_concept_id="OBJECT_CUP" if changed_identity else "OBJECT_BOTTLE",
                )
                records = tracker.update([fresh], 10, self.size)
                self.assertEqual([(item["track_id"], item["state"]) for item in records],
                                 [("O001", "lost"), ("O002", "observed")])

    def test_consecutive_frame_uses_original_prediction_only_geometry(self):
        tracker = ObjectTracker(max_age=12, min_iou=0.5, max_center_distance=0.1)
        tracker.update([detection(10)], 0, self.size)
        tracker.update([detection(12)], 1, self.size)
        # A sudden reversal is near the last box but fails the stricter
        # one-frame predicted-box gate. Gap fallback must not change this case.
        records = tracker.update([detection(10)], 2, self.size)
        self.assertEqual([(item["track_id"], item["state"]) for item in records],
                         [("O001", "lost"), ("O002", "observed")])

    def test_class_gate_prevents_cross_class_identity(self):
        tracker = ObjectTracker()
        tracker.update([detection(label="bottle")], 0, self.size)
        records = tracker.update([detection(label="cup")], 1, self.size)
        self.assertEqual([(record["track_id"], record["class"], record["state"]) for record in records], [
            ("O001", "bottle", "lost"), ("O002", "cup", "observed")
        ])

    def test_accepted_object_identity_survives_raw_cup_bottle_toggle(self):
        tracker = ObjectTracker()
        first = tracker.update([detection(
            label="bottle", accepted_concept_id="OBJECT_BOTTLE", matched_concept="Bottle",
        )], 0, self.size)[0]
        second = tracker.update([detection(
            x=12, label="cup", accepted_concept_id="OBJECT_BOTTLE", matched_concept="Bottle",
        )], 1, self.size)[0]
        self.assertEqual(second["track_id"], first["track_id"])
        self.assertEqual(second["association_label"], "OBJECT_BOTTLE")
        self.assertEqual(second["detector_label"], "cup")
        self.assertEqual(second["class"], "cup")  # Caller canonicalizes the public class.
        self.assertEqual(tracker.finalize()[0]["observed_count"], 2)

    def test_same_raw_detector_label_different_accepted_objects_do_not_merge(self):
        tracker = ObjectTracker()
        tracker.update([detection(label="cup", accepted_concept_id="OBJECT_CUP")], 0, self.size)
        records = tracker.update([detection(label="cup", accepted_concept_id="OBJECT_BOTTLE")], 1, self.size)
        self.assertEqual([(item["track_id"], item["state"]) for item in records], [
            ("O001", "lost"), ("O002", "observed"),
        ])
        self.assertEqual(records[0]["last_association_label"], "OBJECT_CUP")
        self.assertIsNone(records[0]["association_label"])

    def test_explicit_association_label_has_priority_and_validates(self):
        tracker = ObjectTracker()
        tracker.update([detection(label="bottle", accepted_concept_id="RAW_A", association_label="Bottle")], 0, self.size)
        record = tracker.update([detection(label="cup", accepted_concept_id="RAW_B", association_label="Bottle")], 1, self.size)[0]
        self.assertEqual(record["track_id"], "O001")
        for invalid in ("", "  ", 3, []):
            with self.subTest(association_label=invalid), self.assertRaises(ValueError):
                tracker.update([detection(association_label=invalid)], 2, self.size)

    def test_lost_global_verification_fields_are_historical_only(self):
        tracker = ObjectTracker()
        tracker.update([detection(
            accepted_concept_id="OBJECT_BOTTLE", association_label="OBJECT_BOTTLE",
            clip_global_best_concept_id="OBJECT_BOTTLE", clip_global_best_concept="Bottle",
            clip_global_best_similarity=0.3, clip_global_margin=0.05,
            raw_compatible_concept_id="OBJECT_CUP", raw_compatible_similarity=0.22,
            concept_assignment="vlm_confusion_group_correction",
        )], 0, self.size)
        record = tracker.update([], 1, self.size)[0]
        for key in ("clip_global_best_concept_id", "clip_global_best_concept", "clip_global_best_similarity", "clip_global_margin", "association_label",
                    "raw_compatible_concept_id", "raw_compatible_similarity", "concept_assignment"):
            self.assertIsNone(record[key])
        self.assertEqual(record["last_clip_global_best_concept_id"], "OBJECT_BOTTLE")
        self.assertEqual(record["last_clip_global_best_similarity"], 0.3)
        self.assertEqual(record["last_association_label"], "OBJECT_BOTTLE")
        self.assertEqual(record["last_raw_compatible_concept_id"], "OBJECT_CUP")
        self.assertEqual(record["last_raw_compatible_similarity"], 0.22)
        self.assertEqual(record["last_concept_assignment"], "vlm_confusion_group_correction")

    def test_appearance_gate_prevents_spatially_close_identity_switch(self):
        tracker = ObjectTracker()
        tracker.update([detection(appearance=[1, 0])], 0, self.size)
        observed = [record for record in tracker.update([detection(appearance=[0, 1])], 1, self.size) if record["valid"]]
        self.assertEqual(observed[0]["track_id"], "O002")

    def test_invalid_inputs_do_not_advance_state_or_consume_ids(self):
        tracker = ObjectTracker()
        bad = [
            {**detection(), "bbox": [1, 2, 1, 3]},
            {**detection(), "bbox": [-1, 0, 3, 4]},
            {**detection(), "bbox": [0, 0, 201, 20]},
            {**detection(), "bbox": [0, 0, float("nan"), 20]},
            {**detection(), "detector_score": float("inf")},
            {**detection(), "detector_score": 1.1},
            {**detection(), "detector_label": " "},
            detection(appearance=[0, 0]),
            detection(appearance=[1, float("nan")]),
        ]
        for item in bad:
            with self.subTest(item=item), self.assertRaises(ValueError):
                tracker.update([item], 0, self.size)
        self.assertEqual(tracker.update([detection()], 0, self.size)[0]["track_id"], "O001")
        with self.assertRaises(ValueError):
            tracker.update([detection()], 0, self.size)
        with self.assertRaises(ValueError):
            tracker.update([], -1, self.size)
        with self.assertRaises(ValueError):
            tracker.update([], 1, (100, 100))
        self.assertEqual(tracker.update([detection()], 1, self.size)[0]["track_id"], "O001")

    def test_global_assignment_is_one_to_one(self):
        tracker = ObjectTracker(max_center_distance=3)
        tracker.update([detection(10), detection(30)], 0, self.size)
        records = tracker.update([detection(11), detection(12)], 1, self.size)
        self.assertEqual(len(records), 2)
        self.assertEqual({record["track_id"] for record in records}, {"O001", "O002"})
        self.assertTrue(all(record["valid"] for record in records))

    def test_finalize_is_idempotent_and_summaries_do_not_alias(self):
        tracker = ObjectTracker()
        tracker.update([detection()], 2, self.size)
        tracker.update([], 3, self.size)
        first = tracker.finalize()
        first[0]["gaps"].clear()
        self.assertEqual(len(tracker.finish()[0]["gaps"]), 1)
        with self.assertRaises(ValueError):
            tracker.update([], 4, self.size)
        self.assertEqual(ObjectTracker().finalize(), [])

    def test_constructor_and_embedding_dimensions_are_validated(self):
        for kwargs in ({"max_age": 0}, {"max_age": True}, {"min_iou": -0.1}, {"max_center_distance": -1}, {"max_appearance_distance": 3}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ObjectTracker(**kwargs)
        tracker = ObjectTracker()
        tracker.update([detection(appearance=[1, 0])], 0, self.size)
        with self.assertRaises(ValueError):
            tracker.update([detection(appearance=[1, 0, 0])], 1, self.size)
        self.assertEqual(tracker.update([detection(appearance=[1, 0])], 1, self.size)[0]["track_id"], "O001")


if __name__ == "__main__":
    unittest.main()
