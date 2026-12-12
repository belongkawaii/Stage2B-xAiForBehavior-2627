"""Source-index, timestamp, decode, and video round-trip checks."""

from pathlib import Path
import tempfile
import unittest

from PIL import Image

from object_pipeline.sources import open_source


class FolderSourceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def frame(self, name, size=(32, 24), color="red"):
        path = self.root / name
        Image.new("RGB", size, color).save(path)
        return path

    def test_numeric_sort_stride_and_original_indices(self):
        for index in (10, 2, 20, 3):
            self.frame(f"clip_{index}.png")
        with open_source(self.root, stride=2) as source:
            packets = list(source)
            self.assertEqual([packet.frame_index for packet in packets], [2, 10])
            self.assertTrue(all(packet.timestamp_seconds is None for packet in packets))
            self.assertEqual(source.metadata["total_source_frames"], 4)
            self.assertEqual(source.metadata["frame_index_base"], 2)
            self.assertEqual(source.metadata["fps_source"], "unknown")
            self.assertEqual(packets[0].image.mode, "RGB")

    def test_explicit_fps_uses_first_source_index_and_max_samples(self):
        for index in (5, 6, 9, 12):
            self.frame(f"clip_{index}.png")
        with open_source(self.root, fps=2, stride=2, max_frames=2) as source:
            packets = list(source)
        self.assertEqual([packet.frame_index for packet in packets], [5, 9])
        self.assertEqual([packet.timestamp_seconds for packet in packets], [0, 2])

    def test_duplicate_indices_are_rejected(self):
        self.frame("clip_01.png")
        self.frame("other_1.jpg")
        with self.assertRaisesRegex(ValueError, "Duplicate frame index"):
            with open_source(self.root):
                pass

    def test_non_numeric_image_name_is_rejected(self):
        self.frame("preview.png")
        with self.assertRaisesRegex(ValueError, "numeric index"):
            with open_source(self.root):
                pass

    def test_empty_and_corrupt_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "No numbered"):
            with open_source(self.root):
                pass
        (self.root / "frame_1.jpg").write_bytes(b"invalid JPEG")
        with self.assertRaisesRegex(ValueError, "Cannot decode"):
            with open_source(self.root):
                pass

    def test_later_corrupt_frame_is_not_silently_skipped(self):
        self.frame("frame_1.png")
        (self.root / "frame_2.jpg").write_bytes(b"invalid JPEG")
        with open_source(self.root) as source:
            with self.assertRaisesRegex(ValueError, "Cannot decode"):
                list(source)

    def test_inconsistent_dimensions_fail(self):
        self.frame("frame_1.png")
        self.frame("frame_2.png", size=(20, 20))
        with open_source(self.root) as source:
            with self.assertRaisesRegex(ValueError, "dimensions changed"):
                list(source)

    def test_invalid_parameters_fail(self):
        for options in ({"stride": 0}, {"stride": True}, {"max_frames": 0},
                        {"fps": 0}, {"fps": float("nan")}, {"fps": float("inf")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                with open_source(self.root, **options):
                    pass

    def test_packets_survive_source_close_and_source_is_single_use(self):
        self.frame("frame_1.png")
        with open_source(self.root) as source:
            packets = list(source)
            with self.assertRaises(RuntimeError):
                list(source)
        self.assertEqual(packets[0].image.getpixel((0, 0)), (255, 0, 0))


class VideoSourceTests(unittest.TestCase):
    def test_rgb_video_roundtrip_preserves_indices_and_timebase(self):
        try:
            import cv2
            import numpy as np
        except ImportError as error:
            self.skipTest(str(error))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "smoke.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 24))
            if not writer.isOpened():
                self.skipTest("MJPG writer is unavailable")
            try:
                for index in range(6):
                    frame = np.zeros((24, 32, 3), dtype=np.uint8)
                    frame[:, :, 2] = 200 + index
                    writer.write(frame)
            finally:
                writer.release()
            with open_source(path, stride=2, max_frames=2) as source:
                packets = list(source)
                self.assertEqual(source.metadata["source_type"], "video")
                self.assertEqual(source.metadata["frame_index_base"], 0)
                self.assertEqual(source.metadata["total_source_frames"], 6)
                self.assertAlmostEqual(source.metadata["fps"], 10.0)
            self.assertEqual([packet.frame_index for packet in packets], [0, 2])
            self.assertEqual([packet.timestamp_seconds for packet in packets], [0.0, 0.2])
            red, green, blue = packets[0].image.getpixel((0, 0))
            self.assertGreater(red, 190)
            self.assertLess(green, 10)
            self.assertLess(blue, 10)
            with open_source(path, fps=20, stride=2, max_frames=2) as source:
                self.assertEqual([packet.timestamp_seconds for packet in source], [0.0, 0.1])

    def test_unreadable_video_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.mp4"
            path.write_bytes(b"not a video")
            with self.assertRaises(ValueError):
                with open_source(path):
                    pass


if __name__ == "__main__":
    unittest.main()
