"""Build the standalone, unexecuted Google Colab Object-tracking notebook.

The notebook embeds an allowlisted text source snapshot, never images, local
results, private input data, or model weights. Run this generator again whenever
the pipeline or vocabulary changes so its snapshot remains reviewable.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import textwrap


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "Colab" / "VLM_RelationNew_Colab.ipynb"
GROUNDED_REPOSITORY = "IDEA-Research/grounding-dino-tiny"
GROUNDED_REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
GROUNDED_SHA256 = "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"
GROUNDED_FILES = [
    "added_tokens.json", "config.json", "model.safetensors", "preprocessor_config.json",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
]
CLIP_REPOSITORY = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
CLIP_FILES = [
    "config.json", "merges.txt", "preprocessor_config.json", "pytorch_model.bin",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect_source_files(root: Path = ROOT) -> dict[str, str]:
    """Collect only the distributable text needed by the inference program."""
    required = [root / "run_objects.py", root / "Concepts" / "object_candidates.json",
                root / "reused_sources.json", root / "requirements.txt"]
    modules = sorted((root / "object_pipeline").glob("*.py"))
    if not modules or not any(path.name == "grounded_detector.py" for path in modules):
        raise ValueError("The complete Object pipeline including grounded_detector.py is required.")
    result = {}
    for path in [*required, *modules]:
        if not path.is_file():
            raise ValueError(f"Required notebook source is missing: {path}")
        relative = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".py":
            ast.parse(text, filename=relative)
        elif path.suffix == ".json":
            json.loads(text)
        result[relative] = text
    return result


def code_cell(identifier: str, source: str) -> dict:
    source = textwrap.dedent(source).strip() + "\n"
    ast.parse(source, filename=f"notebook:{identifier}")
    return {"cell_type": "code", "id": identifier, "metadata": {},
            "execution_count": None, "outputs": [], "source": source.splitlines(keepends=True)}


def markdown_cell(identifier: str, source: str) -> dict:
    return {"cell_type": "markdown", "id": identifier, "metadata": {},
            "source": (textwrap.dedent(source).strip() + "\n").splitlines(keepends=True)}


def build_notebook(root: Path = ROOT, *, grounded_sha256: str = GROUNDED_SHA256) -> dict:
    if not re.fullmatch(r"[0-9a-f]{64}", grounded_sha256):
        raise ValueError("Supply the verified 64-character SHA256 of the Grounding DINO safetensors checkpoint.")
    source_files = collect_source_files(root)
    hashes = {name: sha256(content.encode("utf-8")) for name, content in source_files.items()}
    model_setup = {
        "grounded_repository": GROUNDED_REPOSITORY, "grounded_revision": GROUNDED_REVISION,
        "grounded_sha256": grounded_sha256, "grounded_files": GROUNDED_FILES,
        "clip_repository": CLIP_REPOSITORY, "clip_revision": CLIP_REVISION, "clip_files": CLIP_FILES,
    }
    cells = [
        markdown_cell("intro", """
            # VLM_RelationNew — Google Colab

            Notebook này tự chứa mã nguồn và bộ concept Object. Bạn chỉ cần mở **một file `.ipynb`**,
            chọn dữ liệu ở ô tiếp theo rồi dùng **Runtime → Run all**. Chọn GPU trong
            **Runtime → Change runtime type** để tăng tốc; CPU cũng được hỗ trợ.

            Luồng xử lý: **video RGB → Grounding DINO Tiny → vùng phía trước người học → kiểm chứng crop bằng
            CLIP → Object + bounding box + track ID**. Desk/Chair bị tắt tracking và vẫn làm đối chứng
            CLIP. Notebook không chạy suy luận Relation.

            Lần đầu cần Internet để cài thư viện và tải trọng số công khai: Grounding DINO Tiny cùng
            CLIP ViT-B/32 (tổng hai bộ trọng số khoảng 1.3 GB; ngoài ra còn các thư viện phụ thuộc).
            **Nên chọn GPU:** Grounding DINO chạy từng frame nên CPU sẽ chậm. Không cần upload thư mục
            Windows `Research`, checkpoint cũ hoặc archive mã nguồn. Notebook **không chứa video,
            ảnh dữ liệu người dùng, model weights hoặc kết quả chạy đã lưu**.

            Chế độ upload sẽ mở hộp chọn **một video RGB**. Với Drive, sửa `INPUT_MODE` và
            `INPUT_PATH` trước Run all; Colab sẽ hỏi quyền mount Drive. Thư mục frame cần ảnh có
            chỉ số số học ở cuối tên. Khi chưa biết FPS gốc, giữ `FPS = None`; timestamp sẽ là `null`
            và không tạo MP4 từ thư mục frame đó.

            Kết quả gồm JSONL từng frame, vòng đời track, preview và video chú thích khi có FPS.
            Track ID chỉ có ý nghĩa trong từng video. Bộ lọc phía trước là heuristic ảnh 2D;
            phát hiện chai nhỏ/bị che và tái định danh qua che khuất dài vẫn cần kiểm tra bằng dữ liệu có nhãn.
        """),
        code_cell("config", """
            # @title 1. Chọn dữ liệu và cấu hình trước khi Run all
            from pathlib import Path

            INPUT_MODE = "upload_video"  # @param ["upload_video", "drive_video", "drive_frames"]
            INPUT_PATH = ""  # @param {type:"string"}
            # Ví dụ Drive video: /content/drive/MyDrive/classroom.mp4
            # Ví dụ Drive frame folder: /content/drive/MyDrive/EduAction_img/drinking/drinking (16)
            FPS = None  # Chỉ nhập số khi biết FPS gốc; None giữ thời gian chưa xác định.
            SUBJECT_BOX = None  # Tùy chọn [x1,y1,x2,y2] chuẩn hóa 0..1 cho người học cố định.
            INCLUDE_CONCEPTS = []  # [] dùng mọi Object được bật; ví dụ ["Bottle", "Laptop"].

            STRIDE = 1  # @param {type:"integer"}
            MAX_FRAMES = 0  # @param {type:"integer"}
            # 0 = xử lý toàn bộ; MAX_FRAMES > 0 chỉ dành cho smoke/debug.
            MAX_AGE = 12  # @param {type:"integer"}
            # Đơn vị frame gốc; 12 frame tương đương 0.48 giây khi video có FPS=25.
            DETECTION_THRESHOLD = 0.20  # @param {type:"number"}
            DETECTOR_IMGSZ = 640  # @param {type:"integer"}
            MIN_CLIP_SIMILARITY = 0.20  # @param {type:"number"}
            MIN_GLOBAL_MARGIN = -0.02  # @param {type:"number"}
            FRONT_OVERLAP = 0.5  # @param {type:"number"}
            TILE_SIZE = 0  # @param {type:"integer"}
            BATCH_SIZE = 16  # @param {type:"integer"}
            THREADS = 2  # @param {type:"integer"}
            DEVICE = "auto"  # @param ["auto", "cpu", "cuda"]
            SAVE_ANNOTATED_VIDEO = True  # @param {type:"boolean"}
            AUTO_DOWNLOAD_ZIP = True  # @param {type:"boolean"}

            WORKSPACE = Path("/content/VLM_RelationNew")
            MODEL_CACHE = Path("/content/vlm_relationnew_models")
            print("Input:", INPUT_MODE, INPUT_PATH or "chọn video khi hộp upload xuất hiện")
        """),
        code_cell("dependencies", """
            # @title 2. Cài thư viện; giữ nguyên cặp PyTorch/TorchVision của Colab
            import importlib.metadata as metadata
            import importlib.util
            import json
            import os
            import subprocess
            import sys
            import tempfile

            try:
                installed_pair = {name: metadata.version(name) for name in ("torch", "torchvision")}
            except metadata.PackageNotFoundError as error:
                raise RuntimeError("Dùng managed runtime Python của Google Colab có sẵn PyTorch/TorchVision.") from error
            major_minor = tuple(int(part) for part in installed_pair["torch"].split("+")[0].split(".")[:2])
            if major_minor < (2, 6):
                raise RuntimeError("Cần PyTorch >= 2.6 để đọc checkpoint CLIP. Chọn runtime Colab mới.")
            requirements = [
                "transformers>=4.49,<6", "scipy>=1.11,<2",
                "Pillow>=10,<14", "huggingface-hub>=0.29,<2", "ipython",
            ]
            # Colab normally has OpenCV; install one headless build only if absent.
            if importlib.util.find_spec("cv2") is None:
                requirements.append("opencv-python-headless>=4.9,<6")
            with tempfile.TemporaryDirectory() as temporary:
                constraints = Path(temporary) / "preserve_torch.txt"
                constraints.write_text("\\n".join(f"{name}=={version}" for name, version in installed_pair.items()) + "\\n")
                subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet",
                                       "--disable-pip-version-check", "-c", str(constraints), *requirements])
            probe = subprocess.run(
                [sys.executable, "-c", "import json, torch, torchvision, cv2; from transformers import AutoModelForZeroShotObjectDetection, GroundingDinoProcessor, CLIPModel, AutoProcessor; print(json.dumps({'torch':torch.__version__,'torchvision':torchvision.__version__,'opencv':cv2.__version__,'cuda':torch.cuda.is_available()}))"],
                check=True, capture_output=True, text=True,
            )
            print(probe.stdout.strip())
            print("Đã kiểm tra imports bằng tiến trình Python mới; không cần restart kernel.")
        """),
    ]
    bundle_code = (
        "# @title 3. Khôi phục mã nguồn và concept đi kèm notebook\n"
        "import hashlib\nimport json\nfrom pathlib import Path\n\n"
        "EMBEDDED_FILES = " + repr(source_files) + "\n\n"
        "EMBEDDED_SHA256 = " + repr(hashes) + "\n\n"
        "WORKSPACE.mkdir(parents=True, exist_ok=True)\n"
        "for relative, content in EMBEDDED_FILES.items():\n"
        "    destination = (WORKSPACE / relative).resolve()\n"
        "    if not destination.is_relative_to(WORKSPACE.resolve()):\n"
        "        raise ValueError(f'Unsafe embedded path: {relative}')\n"
        "    encoded = content.encode('utf-8')\n"
        "    if hashlib.sha256(encoded).hexdigest() != EMBEDDED_SHA256[relative]:\n"
        "        raise ValueError(f'Embedded source checksum mismatch: {relative}')\n"
        "    destination.parent.mkdir(parents=True, exist_ok=True)\n"
        "    destination.write_bytes(encoded)\n"
        "(WORKSPACE / 'notebook_bundle_manifest.json').write_text(json.dumps({'files':EMBEDDED_SHA256,'contains_input_data':False,'contains_model_weights':False}, indent=2), encoding='utf-8')\n"
        "print(f'Đã khôi phục {len(EMBEDDED_FILES)} file mã nguồn/định nghĩa tại {WORKSPACE}.')\n"
    )
    cells.append(code_cell("bundle", bundle_code))
    cells.append(code_cell("input", """
        # @title 4. Mở dữ liệu RGB của bạn
        import math
        import os
        import sys
        import uuid

        if INPUT_MODE not in {"upload_video", "drive_video", "drive_frames"}:
            raise ValueError("INPUT_MODE phải là upload_video, drive_video hoặc drive_frames.")
        if not isinstance(STRIDE, int) or STRIDE < 1 or not isinstance(MAX_AGE, int) or MAX_AGE < STRIDE:
            raise ValueError("STRIDE phải dương và MAX_AGE phải >= STRIDE (đơn vị frame gốc).")
        if not isinstance(MAX_FRAMES, int) or MAX_FRAMES < 0:
            raise ValueError("MAX_FRAMES phải là số nguyên >= 0.")
        if FPS is not None and (not math.isfinite(float(FPS)) or float(FPS) <= 0):
            raise ValueError("FPS phải là số dương hữu hạn hoặc None.")
        if not isinstance(INCLUDE_CONCEPTS, list) or any(not isinstance(value, str) or not value.strip() for value in INCLUDE_CONCEPTS):
            raise ValueError("INCLUDE_CONCEPTS phải là danh sách tên/ID Object, ví dụ ['Bottle'], hoặc [].")
        if INPUT_MODE == "upload_video":
            from google.colab import files
            upload_dir = Path("/content/vlm_relationnew_inputs") / uuid.uuid4().hex[:10]
            upload_dir.mkdir(parents=True)
            previous_cwd = Path.cwd()
            try:
                os.chdir(upload_dir)
                uploaded = files.upload()
            finally:
                os.chdir(previous_cwd)
            if len(uploaded) != 1:
                raise ValueError("Hãy chọn đúng một video RGB cho mỗi lần chạy notebook.")
            SELECTED_INPUT = upload_dir / Path(next(iter(uploaded))).name
            del uploaded
        else:
            if not str(INPUT_PATH).strip():
                raise ValueError("Nhập INPUT_PATH trong ô cấu hình trước khi chạy chế độ Drive.")
            from google.colab import drive
            drive.mount("/content/drive")
            SELECTED_INPUT = Path(INPUT_PATH).expanduser().resolve()
        if INPUT_MODE == "drive_frames":
            if not SELECTED_INPUT.is_dir():
                raise ValueError(f"Không tìm thấy thư mục frame RGB: {SELECTED_INPUT}")
            INPUT_FLAG = "--clip"
        else:
            if not SELECTED_INPUT.is_file():
                raise ValueError(f"Không tìm thấy video RGB: {SELECTED_INPUT}")
            if SELECTED_INPUT.suffix.casefold() not in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
                raise ValueError("Chế độ video nhận .mp4/.avi/.mov/.mkv/.webm/.m4v; frame folder dùng drive_frames.")
            INPUT_FLAG = "--video"
        # Decode preflight in a new interpreter too: compiled packages installed
        # above do not depend on the notebook kernel's prior import state.
        preflight_code = '''
        import json, sys
        from pathlib import Path
        sys.path.insert(0, sys.argv[1])
        from object_pipeline.sources import open_source
        settings = json.loads(sys.argv[3])
        with open_source(Path(sys.argv[2]), **settings) as source:
            print(json.dumps(source.metadata))
        '''
        source_probe = subprocess.run(
            [sys.executable, "-c", preflight_code, str(WORKSPACE), str(SELECTED_INPUT),
             json.dumps({"stride": STRIDE, "fps": FPS, "max_frames": MAX_FRAMES or None})],
            check=True, capture_output=True, text=True,
        )
        INPUT_METADATA = json.loads(source_probe.stdout.strip().splitlines()[-1])
        CREATE_VIDEO = bool(SAVE_ANNOTATED_VIDEO and INPUT_METADATA["fps"] is not None)
        print(json.dumps(INPUT_METADATA, ensure_ascii=False, indent=2))
        if SAVE_ANNOTATED_VIDEO and not CREATE_VIDEO:
            print("FPS chưa biết: giữ timestamp null và xuất JSONL/preview; bỏ MP4 chú thích.")
    """))
    model_code = (
        "# @title 5. Tải model công khai vào cache local (lần đầu cần Internet)\n"
        "MODEL_SETUP = " + repr(model_setup) + "\n"
        + textwrap.dedent("""
            import hashlib
            import subprocess
            import sys
            import textwrap

            MODEL_CACHE.mkdir(parents=True, exist_ok=True)
            GROUNDED_PATH = MODEL_CACHE / "grounding-dino-tiny"
            CLIP_PATH = MODEL_CACHE / "clip-vit-base-patch32"
            setup_code = r'''
            import hashlib, json, sys
            from pathlib import Path
            from huggingface_hub import snapshot_download
            settings = json.loads(sys.argv[1])
            model_cache = Path(sys.argv[2])
            grounded = model_cache / "grounding-dino-tiny"
            def digest(path):
                sha = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        sha.update(chunk)
                return sha.hexdigest()
            snapshot_download(repo_id=settings["grounded_repository"], revision=settings["grounded_revision"],
                              local_dir=str(grounded), allow_patterns=settings["grounded_files"], token=False)
            for name in settings["grounded_files"]:
                path = grounded / name
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"Missing Grounding DINO file after download: {name}")
            if digest(grounded / "model.safetensors") != settings["grounded_sha256"]:
                raise ValueError("Grounding DINO checkpoint checksum mismatch; use a fresh model cache.")
            clip = model_cache / "clip-vit-base-patch32"
            snapshot_download(repo_id=settings["clip_repository"], revision=settings["clip_revision"],
                              local_dir=str(clip), allow_patterns=settings["clip_files"], token=False)
            for name in settings["clip_files"]:
                path = clip / name
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"Missing CLIP file after download: {name}")
            from transformers import AutoModelForZeroShotObjectDetection, GroundingDinoProcessor, CLIPModel, AutoProcessor
            detector_processor = GroundingDinoProcessor.from_pretrained(str(grounded), local_files_only=True)
            detector_instance = AutoModelForZeroShotObjectDetection.from_pretrained(str(grounded), local_files_only=True)
            processor = AutoProcessor.from_pretrained(str(clip), local_files_only=True)
            clip_instance = CLIPModel.from_pretrained(str(clip), local_files_only=True)
            record = {**settings, "grounded_file_bytes": sum((grounded / name).stat().st_size for name in settings["grounded_files"]),
                      "clip_file_bytes": sum((clip / name).stat().st_size for name in settings["clip_files"]),
                      "models_loaded_locally": True}
            (model_cache / "model_downloads.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            print(json.dumps(record, indent=2))
            '''
            subprocess.check_call([sys.executable, "-c", textwrap.dedent(setup_code),
                                   json.dumps(MODEL_SETUP), str(MODEL_CACHE)])
            print("Model đã có local; suy luận không tự tải checkpoint.")
        """).strip() + "\n"
    )
    cells.append(code_cell("models", model_code))
    cells.append(code_cell("run", """
        # @title 6. Chạy Object detection / CLIP / tracking
        from datetime import datetime, timezone
        import importlib.util
        import json
        import subprocess
        import sys
        import uuid

        device_probe = subprocess.run([sys.executable, "-c", "import json,torch; print(json.dumps({'cuda':torch.cuda.is_available()}))"],
                                      check=True, capture_output=True, text=True)
        has_cuda = json.loads(device_probe.stdout.strip().splitlines()[-1])["cuda"]
        ACTUAL_DEVICE = ("cuda" if has_cuda else "cpu") if DEVICE == "auto" else DEVICE
        if ACTUAL_DEVICE == "cuda" and not has_cuda:
            raise ValueError("DEVICE=cuda nhưng runtime chưa có GPU. Chọn GPU runtime hoặc DEVICE=auto/cpu.")
        torchvision_spec = importlib.util.find_spec("torchvision")
        if torchvision_spec is None or torchvision_spec.origin is None:
            raise RuntimeError("Không tìm thấy torchvision trong runtime hiện tại.")
        global_vision_deps = Path(torchvision_spec.origin).resolve().parent.parent
        run_name = datetime.now(timezone.utc).strftime("colab_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
        RUN_DIR = WORKSPACE / "Results" / run_name
        command = [
            sys.executable, "-B", "-u", str(WORKSPACE / "run_objects.py"),
            INPUT_FLAG, str(SELECTED_INPUT), "--output", str(RUN_DIR),
            "--detector", "grounded", "--object-model", str(GROUNDED_PATH),
            "--clip-model", str(CLIP_PATH), "--vision-deps", str(global_vision_deps),
            "--detector-imgsz", str(DETECTOR_IMGSZ), "--detector-device", ACTUAL_DEVICE, "--device", ACTUAL_DEVICE,
            "--stride", str(STRIDE), "--max-age", str(MAX_AGE),
            "--detection-threshold", str(DETECTION_THRESHOLD), "--front-overlap", str(FRONT_OVERLAP),
            "--min-clip-similarity", str(MIN_CLIP_SIMILARITY), "--min-global-margin", str(MIN_GLOBAL_MARGIN),
            "--tile-size", str(TILE_SIZE), "--batch-size", str(BATCH_SIZE), "--threads", str(THREADS), "--preview",
        ]
        if FPS is not None:
            command += ["--fps", str(FPS)]
        if MAX_FRAMES:
            command += ["--max-frames", str(MAX_FRAMES)]
        if SUBJECT_BOX is not None:
            if not isinstance(SUBJECT_BOX, (list, tuple)) or len(SUBJECT_BOX) != 4:
                raise ValueError("SUBJECT_BOX phải là [x1,y1,x2,y2] chuẩn hóa hoặc None.")
            command += ["--subject-box", *map(str, SUBJECT_BOX)]
        for concept in INCLUDE_CONCEPTS:
            command += ["--include-concept", str(concept)]
        if CREATE_VIDEO:
            command.append("--annotated-video")
        print("Device:", ACTUAL_DEVICE)
        print("Input:", SELECTED_INPUT)
        print("Output:", RUN_DIR)
        subprocess.check_call(command, cwd=WORKSPACE)
        index_path = RUN_DIR / "object_tracks.json"
        RESULT_INDEX = json.loads(index_path.read_text(encoding="utf-8"))
        if RESULT_INDEX.get("status") != "completed":
            raise RuntimeError("Run chưa completed; kiểm tra run_manifest.json trước khi sử dụng kết quả.")
        runtime_record = {"input_mode": INPUT_MODE, "device": ACTUAL_DEVICE,
                          "bundle_sha256": EMBEDDED_SHA256, "model_setup": MODEL_SETUP,
                          "input_metadata": INPUT_METADATA, "notebook_contains_input_data": False}
        (RUN_DIR / "colab_runtime.json").write_text(json.dumps(runtime_record, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Completed:", index_path)
    """))
    cells.append(code_cell("inspect", """
        # @title 7. Xem Object, preview và video chú thích
        from IPython.display import HTML, Image as DisplayImage, Video, display
        import html
        import shutil
        import subprocess

        rows = []
        for clip in RESULT_INDEX["clips"]:
            rows.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in
                        (clip["video_id"], clip["frame_count"], clip["track_count"], clip["observed_object_count"], clip["lost_object_count"])) + "</tr>")
        display(HTML("<table><tr><th>Video</th><th>Frames</th><th>Tracks</th><th>Observed</th><th>Lost</th></tr>" + "".join(rows) + "</table>"))
        for clip in RESULT_INDEX["clips"][:3]:
            print(clip["video_id"], clip.get("class_observation_counts", {}))
            if clip.get("preview_file"):
                preview = RUN_DIR / clip["preview_file"]
                if preview.is_file():
                    display(DisplayImage(filename=str(preview)))
            if clip.get("annotated_video_file"):
                annotated = RUN_DIR / clip["annotated_video_file"]
                browser_video = annotated.with_name("annotated_browser.mp4")
                ffmpeg = shutil.which("ffmpeg")
                if ffmpeg:
                    result = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(annotated),
                                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(browser_video)],
                                            capture_output=True, text=True)
                    if result.returncode:
                        print("Không chuyển được H264 để xem inline; MP4 gốc vẫn nằm trong ZIP.")
                        browser_video.unlink(missing_ok=True)
                if browser_video.is_file() and browser_video.stat().st_size <= 40 * 1024 * 1024:
                    display(Video(filename=str(browser_video), embed=True, width=800))
                elif browser_video.is_file():
                    print("Video > 40 MB; tải ZIP để xem đầy đủ, tránh nhúng file lớn vào notebook.")
                else:
                    print("MP4 gốc được giữ trong ZIP; runtime cần ffmpeg/libx264 để xem inline.")
        print("Chỉ Object valid=true là quan sát hiện tại. Lost có bbox=null và vị trí cũ chỉ là lịch sử.")
    """))
    cells.append(code_cell("download", """
        # @title 8. Đóng gói và tải kết quả của lần chạy hiện tại
        from google.colab import files
        import shutil

        archive_base = Path("/content") / (RUN_DIR.name + "_results")
        RESULT_ZIP = Path(shutil.make_archive(str(archive_base), "zip", root_dir=RUN_DIR.parent, base_dir=RUN_DIR.name))
        print(f"ZIP kết quả: {RESULT_ZIP} ({RESULT_ZIP.stat().st_size / 1024 / 1024:.1f} MB)")
        print("ZIP chỉ gồm output của lần chạy này; không gồm video RGB đầu vào hoặc checkpoint model.")
        if AUTO_DOWNLOAD_ZIP:
            files.download(str(RESULT_ZIP))
    """))
    cells.append(markdown_cell("notes", """
        Kết quả trong máy ảo Colab có thể mất khi runtime kết thúc; tải ZIP trước khi ngắt phiên.
        Mỗi lần chạy dùng thư mục mới, giữ kết quả trước đó. Với video dài, chạy trên GPU và dùng
        dữ liệu trong Drive thay cho upload qua browser. Có thể thử `MAX_FRAMES` nhỏ để kiểm tra
        đường dẫn/cấu hình rồi đặt lại `0` để xử lý toàn bộ.

        Nguồn trọng số/mã thư viện: [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny),
        [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32),
        [Hugging Face download API](https://huggingface.co/docs/huggingface_hub/guides/download).
        Đây là notebook được đóng gói từ sandbox; các ô được để **chưa thực thi**.
    """))
    notebook = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"},
                     "colab": {"name": "VLM_RelationNew_Colab.ipynb", "provenance": []},
                     "vlm_relationnew": {"source_hashes": hashes, "model_setup": model_setup,
                                          "build_time_utc": datetime.now(timezone.utc).isoformat(),
                                          "contains_input_data": False, "contains_model_weights": False}},
        "cells": cells,
    }
    validate_notebook(notebook)
    return notebook


def validate_notebook(notebook: dict) -> None:
    if notebook.get("nbformat") != 4 or notebook.get("nbformat_minor") != 5:
        raise ValueError("Expected Jupyter notebook format 4.5.")
    ids = set()
    for cell in notebook["cells"]:
        if cell["id"] in ids:
            raise ValueError("Notebook cell IDs must be unique.")
        ids.add(cell["id"])
        if cell["cell_type"] == "code":
            if cell["outputs"] or cell["execution_count"] is not None:
                raise ValueError("The distributed notebook must contain no execution outputs.")
            ast.parse("".join(cell["source"]), filename=f"notebook:{cell['id']}")
    bundle = next((cell for cell in notebook["cells"] if cell["id"] == "bundle"), None)
    if bundle is None:
        raise ValueError("A standalone notebook must include its source bundle.")
    assignments = {}
    for node in ast.parse("".join(bundle["source"])).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"EMBEDDED_FILES", "EMBEDDED_SHA256"}:
                    assignments[target.id] = ast.literal_eval(node.value)
    files, hashes = assignments.get("EMBEDDED_FILES"), assignments.get("EMBEDDED_SHA256")
    if not isinstance(files, dict) or not isinstance(hashes, dict) or set(files) != set(hashes):
        raise ValueError("Embedded files and checksums must align.")
    required = {"run_objects.py", "Concepts/object_candidates.json", "reused_sources.json", "requirements.txt"}
    if not required.issubset(files):
        raise ValueError("The standalone source bundle is incomplete.")
    for name, content in files.items():
        allowed = name in required or (name.startswith("object_pipeline/") and name.endswith(".py"))
        if not allowed or ".." in Path(name).parts or Path(name).is_absolute() or "\\" in name:
            raise ValueError(f"Unsafe or disallowed embedded file: {name}")
        if sha256(content.encode("utf-8")) != hashes[name]:
            raise ValueError(f"Embedded source checksum mismatch: {name}")
        if name.endswith(".py"):
            ast.parse(content, filename=name)
    if notebook["metadata"]["vlm_relationnew"]["source_hashes"] != hashes:
        raise ValueError("Notebook source metadata and embedded checksums disagree.")


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--grounded-sha256", default=GROUNDED_SHA256)
    args = parser.parse_args(argv)
    notebook = build_notebook(grounded_sha256=args.grounded_sha256)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(output)
    print(f"{len(notebook['cells'])} cells, {len(notebook['metadata']['vlm_relationnew']['source_hashes'])} embedded files, {output.stat().st_size} bytes")
    return output


if __name__ == "__main__":
    main()
