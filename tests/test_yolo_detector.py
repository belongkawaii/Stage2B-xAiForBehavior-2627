"""Verify the optional YOLO adapter without installing or downloading a model."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from object_pipeline.yolo_detector import YoloDetector


class FakeImage:
    def __init__(self, width=100, height=80):
        self.size = width, height

    def convert(self, mode):
        return self

    def crop(self, box):
        return FakeImage(box[2] - box[0], box[3] - box[1])


class FakeModel:
    names = {0: "person", 39: "bottle", 60: "dining_table", 67: "cell_phone"}

    def __init__(self, model_path=None, task=None):
        self.model_path, self.task, self.calls = model_path, task, []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        boxes = SimpleNamespace(xyxy=[[2, 3, 10, 12], [20, 20, 40, 50]], conf=[0.8, 0.7], cls=[39, 0])
        return [SimpleNamespace(boxes=boxes, names=self.names)]


class YoloDetectorTests(unittest.TestCase):
    def test_missing_local_model_fails_before_backend_import(self):
        with patch.dict("sys.modules", {"ultralytics": None}):
            with self.assertRaisesRegex(FileNotFoundError, "never downloads"):
                with YoloDetector(Path("missing-local-checkpoint.pt")):
                    pass

    def test_only_local_detection_checkpoint_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.yaml"
            path.write_text("not a checkpoint", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "local detection .pt"):
                with YoloDetector(path):
                    pass

    def test_context_loads_exact_local_path_and_reports_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            path.write_bytes(b"fixture only")
            module = SimpleNamespace(YOLO=FakeModel, __version__="test-version")
            with patch.dict("sys.modules", {"ultralytics": module}):
                with YoloDetector(path) as detector:
                    self.assertEqual(detector._model.model_path, str(path.resolve()))
                    self.assertEqual(detector._model.task, "detect")
                    metadata = detector.metadata()
                    self.assertIn("cell phone", metadata["supported_detector_labels"])
                    self.assertIn("dining table", metadata["supported_detector_labels"])
                    self.assertEqual(metadata["imgsz"], 960)
                self.assertIsNone(detector._model)

    def test_original_coords_classes_and_view_evidence(self):
        detector = YoloDetector(Path("unused.pt"), tile_size=40)
        detector._model = FakeModel()
        detections = detector.detect(FakeImage())
        self.assertIn("person", {item["detector_label"] for item in detections})
        bottles = [item for item in detections if item["detector_label"] == "bottle"]
        self.assertIn([62.0, 43.0, 70.0, 52.0], [item["bbox"] for item in bottles])
        self.assertEqual({item["detector_view"] for item in bottles}, {"full", "tile"})
        self.assertTrue(all(call["imgsz"] == 960 and call["conf"] == 0.12 for call in detector._model.calls))
        self.assertTrue(all(0 <= item["bbox"][0] < item["bbox"][2] <= 100 for item in detections))

    def test_nms_deduplicates_same_class_but_preserves_person(self):
        class DuplicateModel(FakeModel):
            def predict(self, **kwargs):
                boxes = SimpleNamespace(xyxy=[[2, 3, 10, 12]] * 3, conf=[0.8, 0.6, 0.7], cls=[39, 39, 0])
                return [SimpleNamespace(boxes=boxes, names=self.names)]

        detector = YoloDetector(Path("unused.pt"))
        detector._model = DuplicateModel()
        result = detector.detect(FakeImage())
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["detector_score"], 0.8)

    def test_artificial_tile_edges_are_rejected(self):
        class EdgeModel(FakeModel):
            def predict(self, **kwargs):
                boxes = SimpleNamespace(xyxy=[[0, 0, 40, 40]], conf=[0.8], cls=[39])
                return [SimpleNamespace(boxes=boxes, names=self.names)]

        detector = YoloDetector(Path("unused.pt"), tile_size=40)
        detector._model = EdgeModel()
        result = detector.detect(FakeImage())
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["bbox"], [0.0, 0.0, 40.0, 40.0])
        self.assertEqual(result[0]["detector_view"], "full")

    def test_context_and_valid_parameters_are_required(self):
        with self.assertRaises(RuntimeError):
            YoloDetector(Path("unused.pt")).detect(FakeImage())
        for kwargs in ({"threshold": float("nan")}, {"nms_iou": 0}, {"tile_size": -1}, {"imgsz": 16}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    YoloDetector(Path("unused.pt"), **kwargs)

    def test_pipeline_cuda_alias_selects_ultralytics_first_gpu(self):
        detector = YoloDetector(Path("unused.pt"), device="cuda")
        detector._model = FakeModel()
        detector.detect(FakeImage())
        self.assertEqual(detector._model.calls[0]["device"], "0")


if __name__ == "__main__":
    unittest.main()
