"""Checks for conservative subject locking and current-frame front filtering."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from object_pipeline.subject import SubjectRegionSelector, filter_front_objects


def person(box, score=0.9):
    return {"bbox": box, "detector_label": "person", "detector_score": score}


def obj(box):
    return {"bbox": box, "detector_label": "bottle", "detector_score": 0.8}


class SubjectRegionTests(unittest.TestCase):
    size = (200, 100)

    def test_selects_dominant_foreground_subject_not_background_people(self):
        selector = SubjectRegionSelector()
        foreground = person([65, 10, 135, 95])
        background = person([5, 5, 35, 45])
        state = selector.update([background, foreground], 0, self.size)
        self.assertTrue(state["valid"])
        self.assertEqual(state["bbox"], foreground["bbox"])
        self.assertEqual(state["subject_id"], "subject_01")
        self.assertEqual(state["selection_method"], "foreground_size_center")
        self.assertIn("not_gaze_or_depth", state["front_region_policy"])

    def test_initial_ambiguous_people_are_not_arbitrarily_selected(self):
        selector = SubjectRegionSelector()
        result = selector.update([person([40, 10, 90, 90]), person([110, 10, 160, 90])], 0, self.size)
        self.assertFalse(result["valid"])
        self.assertEqual(result["reason"], "ambiguous_foreground_subject")

    def test_missing_subject_does_not_switch_to_distant_background(self):
        selector = SubjectRegionSelector(max_age=3)
        selector.update([person([60, 10, 130, 95])], 0, self.size)
        state = selector.update([person([155, 5, 190, 45])], 1, self.size)
        self.assertFalse(state["valid"])
        self.assertEqual(state["state"], "missing")
        self.assertIsNone(state["bbox"])
        self.assertIsNone(state["front_region"])
        self.assertEqual(state["last_observed_bbox"], [60, 10, 130, 95])
        expired = selector.update([person([155, 5, 190, 45])], 4, self.size)
        self.assertEqual(expired["reason"], "subject_lock_expired")
        self.assertFalse(expired["valid"])

    def test_small_background_person_inside_old_box_cannot_take_over(self):
        selector = SubjectRegionSelector()
        selector.update([person([60, 10, 140, 95])], 0, self.size)
        result = selector.update([person([90, 15, 110, 45])], 1, self.size)
        self.assertFalse(result["valid"])

    def test_missing_subject_rejects_all_objects_despite_historical_box(self):
        selector = SubjectRegionSelector()
        selector.update([person([60, 10, 140, 95])], 0, self.size)
        missing = selector.update([], 1, self.size)
        kept, rejected = filter_front_objects([obj([80, 40, 95, 65])], missing)
        self.assertEqual(kept, [])
        self.assertEqual(rejected[0]["rejection_reason"], "subject_region_unavailable")

    def test_reappearing_subject_within_age_reuses_spatial_lock(self):
        selector = SubjectRegionSelector(max_age=3)
        selector.update([person([60, 10, 140, 95])], 0, self.size)
        selector.update([], 1, self.size)
        result = selector.update([person([63, 10, 143, 95])], 3, self.size)
        self.assertTrue(result["valid"])
        self.assertEqual(result["selection_method"], "locked_spatial_continuity")

    def test_front_region_keeps_lower_workspace_rejects_above_and_far(self):
        selector = SubjectRegionSelector(manual_box=[0.3, 0.1, 0.7, 0.9])
        subject = selector.update([], 0, self.size)
        objects = [obj([80, 40, 100, 60]), obj([80, 0, 100, 20]), obj([160, 40, 180, 60])]
        kept, rejected = filter_front_objects(objects, subject)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["bbox"], [80, 40, 100, 60])
        self.assertEqual(kept[0]["subject_region_overlap"], 1)
        self.assertEqual(len(rejected), 2)
        self.assertTrue(all(item["rejection_reason"] == "object_center_outside_front_region" for item in rejected))
        self.assertNotIn("subject_id", objects[0])

    def test_manual_normalized_box_and_image_boundary_clipping(self):
        selector = SubjectRegionSelector(manual_box=[0, 0, 1, 1])
        result = selector.update([], 0, self.size)
        self.assertEqual(result["state"], "manual")
        self.assertEqual(result["bbox"], [0, 0, 200, 100])
        self.assertEqual(result["front_region"], [0, 20, 200, 100])
        self.assertEqual(selector.update([], 10, self.size)["state"], "manual")

    def test_center_and_object_area_overlap_are_both_required(self):
        subject = {"valid": True, "subject_id": "subject_01", "front_region": [10, 10, 30, 30]}
        # The first box's center lies inside but only 1/4 of its area is covered.
        kept, rejected = filter_front_objects([obj([0, 0, 40, 40]), obj([0, 10, 20, 30])], subject, 0.5)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["subject_region_overlap"], 0.5)
        self.assertEqual(rejected[0]["rejection_reason"], "insufficient_subject_region_overlap")
        self.assertEqual(rejected[0]["subject_region_overlap"], 0.25)

    def test_tiny_or_weak_people_cannot_establish_foreground_subject(self):
        for people in ([person([95, 40, 105, 50])], [person([60, 10, 140, 95], 0.2)]):
            with self.subTest(people=people):
                self.assertFalse(SubjectRegionSelector().update(people, 0, self.size)["valid"])

    def test_invalid_boundaries_and_inputs_do_not_advance_selector(self):
        for box in ([0, 0, 0, 1], [-0.1, 0, 1, 1], [0, 0, 1.1, 1], [0, 0, float("nan"), 1]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                SubjectRegionSelector(manual_box=box)
        selector = SubjectRegionSelector()
        for people in ([person([-1, 0, 20, 40])], [person([0, 0, 20, 40], float("nan"))]):
            with self.subTest(people=people), self.assertRaises(ValueError):
                selector.update(people, 0, self.size)
        self.assertTrue(selector.update([person([60, 10, 140, 95])], 0, self.size)["valid"])
        with self.assertRaises(ValueError):
            selector.update([], 0, self.size)
        with self.assertRaises(ValueError):
            selector.update([], 1, (100, 100))
        with self.assertRaises(ValueError):
            filter_front_objects([], {"valid": True, "front_region": [1, 1, 0, 0]})
        with self.assertRaises(ValueError):
            filter_front_objects([], {"valid": False}, min_overlap=1.1)


if __name__ == "__main__":
    unittest.main()
