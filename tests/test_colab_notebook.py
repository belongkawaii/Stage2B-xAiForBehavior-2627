"""Validate the single-file Colab deliverable without network or model downloads."""

import ast
from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "Colab" / "build_notebook.py"
NOTEBOOK = ROOT / "Colab" / "VLM_RelationNew_Colab.ipynb"
spec = importlib.util.spec_from_file_location("vlm_colab_builder", GENERATOR)
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def cell_code(notebook, identifier):
    return "".join(next(cell for cell in notebook["cells"] if cell["id"] == identifier)["source"])


def literal_assignments(code, names):
    values = {}
    for node in ast.parse(code).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    values[target.id] = ast.literal_eval(node.value)
    return values


class ColabNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

    def test_notebook_and_every_code_cell_are_valid_and_unexecuted(self):
        builder.validate_notebook(self.notebook)
        ids = [cell["id"] for cell in self.notebook["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        for cell in self.notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
                ast.parse("".join(cell["source"]))
        setup = literal_assignments(cell_code(self.notebook, "models"), {"setup_code"})["setup_code"]
        ast.parse(textwrap.dedent(setup))
        preflight = literal_assignments(cell_code(self.notebook, "input"), {"preflight_code"})["preflight_code"]
        ast.parse(preflight)

    def test_bundle_is_complete_current_and_contains_only_allowlisted_text(self):
        embedded = literal_assignments(cell_code(self.notebook, "bundle"), {"EMBEDDED_FILES", "EMBEDDED_SHA256"})
        expected = builder.collect_source_files(ROOT)
        self.assertEqual(embedded["EMBEDDED_FILES"], expected, "Regenerate the notebook after source changes.")
        self.assertEqual(embedded["EMBEDDED_SHA256"], {
            name: builder.sha256(content.encode("utf-8")) for name, content in expected.items()
        })
        for name in expected:
            self.assertFalse(name.startswith(("Results/", "Models/", "Dataset/", "tests/")))
            self.assertNotIn(Path(name).suffix.casefold(), {".pt", ".bin", ".jpg", ".png", ".mp4", ".zip"})
        self.assertFalse(self.notebook["metadata"]["vlm_relationnew"]["contains_input_data"])
        self.assertFalse(self.notebook["metadata"]["vlm_relationnew"]["contains_model_weights"])

    def test_bundle_materializes_independently_and_its_cli_help_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary) / "VLM_RelationNew"
            with redirect_stdout(io.StringIO()):
                exec(compile(cell_code(self.notebook, "bundle"), "bundle", "exec"), {"WORKSPACE": workspace})
            self.assertTrue((workspace / "object_pipeline" / "grounded_detector.py").is_file())
            self.assertTrue((workspace / "Concepts" / "object_candidates.json").is_file())
            result = subprocess.run([sys.executable, "-B", str(workspace / "run_objects.py"), "--help"],
                                    cwd=workspace, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            for option in ("--video", "--clip", "--detector", "--detector-imgsz", "--detector-device", "--vision-deps", "--include-concept"):
                self.assertIn(option, result.stdout)
            from PIL import Image
            frames = Path(temporary) / "frames"
            frames.mkdir()
            Image.new("RGB", (32, 24), "blue").save(frames / "frame_1.png")
            preflight = literal_assignments(cell_code(self.notebook, "input"), {"preflight_code"})["preflight_code"]
            probe = subprocess.run([sys.executable, "-B", "-c", preflight, str(workspace), str(frames),
                                    json.dumps({"stride": 1, "fps": None, "max_frames": None})],
                                   cwd=workspace, capture_output=True, text=True)
            self.assertEqual(probe.returncode, 0, probe.stderr)
            info = json.loads(probe.stdout)
            self.assertEqual(info["source_type"], "frame_folder")
            self.assertEqual(info["width"], 32)
            self.assertIsNone(info["fps"])

    def test_model_download_sources_are_pinned_and_only_pytorch_clip_is_requested(self):
        settings = self.notebook["metadata"]["vlm_relationnew"]["model_setup"]
        self.assertEqual(settings["grounded_repository"], "IDEA-Research/grounding-dino-tiny")
        self.assertEqual(settings["grounded_revision"], "a2bb814dd30d776dcf7e30523b00659f4f141c71")
        self.assertEqual(settings["grounded_sha256"], "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3")
        self.assertIn("model.safetensors", settings["grounded_files"])
        self.assertNotIn("pytorch_model.bin", settings["grounded_files"])
        self.assertEqual(settings["clip_revision"], "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
        self.assertIn("pytorch_model.bin", settings["clip_files"])
        self.assertNotIn("tf_model.h5", settings["clip_files"])
        self.assertNotIn("flax_model.msgpack", settings["clip_files"])
        source = cell_code(self.notebook, "models")
        self.assertIn('token=False', source)
        self.assertIn('local_files_only=True', source)
        self.assertIn('checksum mismatch', source)

    def test_install_preserves_existing_torch_pair_without_unused_detector_dependencies(self):
        source = cell_code(self.notebook, "dependencies")
        requirements = literal_assignments(source, {"requirements"})["requirements"]
        self.assertTrue(any(item.startswith("transformers>=4.49,<6") for item in requirements))
        self.assertFalse(any(item.startswith(("torch", "mediapipe", "ultralytics")) for item in requirements))
        self.assertIn('metadata.version(name) for name in ("torch", "torchvision")', source)
        self.assertIn('"-c", str(constraints)', source)
        self.assertIn("AutoModelForZeroShotObjectDetection, GroundingDinoProcessor", source)

    def test_defaults_use_every_frame_and_unknown_folder_fps(self):
        config = literal_assignments(cell_code(self.notebook, "config"),
                                     {"INPUT_MODE", "INPUT_PATH", "FPS", "STRIDE", "MAX_FRAMES", "MAX_AGE", "DEVICE",
                                      "DETECTION_THRESHOLD", "DETECTOR_IMGSZ"})
        self.assertEqual(config["INPUT_MODE"], "upload_video")
        self.assertEqual(config["INPUT_PATH"], "")
        self.assertIsNone(config["FPS"])
        self.assertEqual(config["STRIDE"], 1)
        self.assertEqual(config["MAX_FRAMES"], 0)
        self.assertEqual(config["MAX_AGE"], 12)
        self.assertEqual(config["DEVICE"], "auto")
        self.assertEqual(config["DETECTION_THRESHOLD"], 0.2)
        self.assertEqual(config["DETECTOR_IMGSZ"], 640)
        source = cell_code(self.notebook, "input")
        for mode in ("upload_video", "drive_video", "drive_frames"):
            self.assertIn(mode, source)
        self.assertIn('INPUT_METADATA["fps"] is not None', source)
        self.assertIn('files.upload()', source)
        self.assertIn('drive.mount("/content/drive")', source)

    def test_run_uses_local_grounded_model_and_a_fresh_output_then_downloads_only_results(self):
        run = cell_code(self.notebook, "run")
        self.assertIn('"--detector", "grounded"', run)
        self.assertIn('"--object-model", str(GROUNDED_PATH)', run)
        self.assertIn('"--clip-model", str(CLIP_PATH)', run)
        self.assertIn('"--vision-deps", str(global_vision_deps)', run)
        self.assertIn('uuid.uuid4().hex[:8]', run)
        self.assertIn('get("status") != "completed"', run)
        inspect = cell_code(self.notebook, "inspect")
        self.assertIn('"libx264"', inspect)
        self.assertIn('"yuv420p"', inspect)
        download = cell_code(self.notebook, "download")
        self.assertIn('root_dir=RUN_DIR.parent, base_dir=RUN_DIR.name', download)
        self.assertIn('files.download(str(RESULT_ZIP))', download)

    def test_validator_rejects_stored_outputs_and_corrupt_bundle(self):
        notebook = deepcopy(self.notebook)
        cell = next(cell for cell in notebook["cells"] if cell["cell_type"] == "code")
        cell["outputs"] = [{"output_type": "stream", "name": "stdout", "text": "private result"}]
        with self.assertRaisesRegex(ValueError, "no execution outputs"):
            builder.validate_notebook(notebook)
        notebook = deepcopy(self.notebook)
        notebook["metadata"]["vlm_relationnew"]["source_hashes"]["run_objects.py"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "metadata"):
            builder.validate_notebook(notebook)


if __name__ == "__main__":
    unittest.main()
