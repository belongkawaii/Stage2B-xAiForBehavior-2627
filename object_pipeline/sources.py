"""Read RGB videos or numbered frame folders without changing source indices.

The folder ordering follows ``image_frames`` from LLM_Relation_Unified, while
video decoding and explicit timing metadata are independent of its pose code.
Only selected images are decoded; skipped frames are never called observations.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Iterator

from PIL import Image, UnidentifiedImageError


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class FramePacket:
    frame_index: int
    timestamp_seconds: float | None
    image: Image.Image
    source_name: str


def _positive_integer(value: int | None, name: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _valid_fps(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _read_image(path: Path) -> Image.Image:
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            rgb.load()
    except (OSError, ValueError, UnidentifiedImageError) as error:
        raise ValueError(f"Cannot decode RGB frame {path}: {error}") from error
    if rgb.width < 1 or rgb.height < 1:
        raise ValueError(f"RGB frame has invalid dimensions: {path}")
    return rgb


class _FolderSource:
    def __init__(self, path: Path, stride: int, fps: float | None, max_frames: int | None):
        indexed: dict[int, Path] = {}
        for item in path.iterdir():
            if not item.is_file() or item.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            match = re.search(r"(\d+)$", item.stem)
            if match is None:
                raise ValueError(f"Frame filename must end in a numeric index: {item.name}")
            index = int(match.group(1))
            if index in indexed:
                raise ValueError(
                    f"Duplicate frame index {index}: {indexed[index].name} and {item.name}"
                )
            indexed[index] = item
        if not indexed:
            raise ValueError(f"No numbered RGB image frames found in {path}")
        ordered = sorted(indexed.items())
        self._first_index, first_path = ordered[0]
        first_image = _read_image(first_path)
        self._size = first_image.size
        first_image.close()
        self._selected = ordered[::stride]
        if max_frames is not None:
            self._selected = self._selected[:max_frames]
        self._fps = fps
        self._closed = False
        self._iterated = False
        self.metadata = {
            "source_type": "frame_folder",
            "path": str(path),
            "frame_index_base": self._first_index,
            "fps": fps,
            "fps_source": "explicit_override" if fps is not None else "unknown",
            "width": self._size[0],
            "height": self._size[1],
            "total_source_frames": len(ordered),
            "selected_frame_count": len(self._selected),
            "timestamp_origin": (
                f"(frame_index - {self._first_index}) / fps; first folder frame is time zero"
                if fps is not None else "unknown; source image indices do not establish a frame rate"
            ),
            "stride": stride,
        }

    def __iter__(self) -> Iterator[FramePacket]:
        if self._closed or self._iterated:
            raise RuntimeError("A frame source is single-use and must be open during iteration.")
        self._iterated = True
        for index, path in self._selected:
            if self._closed:
                raise RuntimeError("The frame source was closed during iteration.")
            image = _read_image(path)
            if image.size != self._size:
                image.close()
                raise ValueError(
                    f"Frame dimensions changed at {path.name}; expected {self._size}."
                )
            timestamp = (index - self._first_index) / self._fps if self._fps is not None else None
            yield FramePacket(index, timestamp, image, path.name)

    def close(self) -> None:
        self._closed = True


class _VideoSource:
    def __init__(self, path: Path, stride: int, fps: float | None, max_frames: int | None):
        try:
            import cv2
        except ImportError as error:
            raise RuntimeError("OpenCV is required for video input. Install opencv-python.") from error
        self._cv2 = cv2
        self._capture = cv2.VideoCapture(str(path))
        self._closed = False
        self._iterated = False
        self._stride = stride
        self._max_frames = max_frames
        self._name = path.name
        try:
            if not self._capture.isOpened():
                raise ValueError(f"Cannot open RGB video: {path}")
            ok, first = self._capture.read()
            if not ok or first is None:
                raise ValueError(f"Video contains no decodable RGB frames: {path}")
            self._first = first
            self._size = (int(first.shape[1]), int(first.shape[0]))
            reported_fps = _valid_fps(self._capture.get(cv2.CAP_PROP_FPS))
            self._fps = fps if fps is not None else reported_fps
            reported_count = self._capture.get(cv2.CAP_PROP_FRAME_COUNT)
            total = (
                int(reported_count)
                if math.isfinite(reported_count) and reported_count >= 1 else None
            )
            self.metadata = {
                "source_type": "video",
                "path": str(path),
                "frame_index_base": 0,
                "fps": self._fps,
                "fps_source": (
                    "explicit_override" if fps is not None else
                    "video_metadata" if reported_fps is not None else "unknown"
                ),
                "reported_video_fps": reported_fps,
                "width": self._size[0],
                "height": self._size[1],
                "total_source_frames": total,
                "source_frame_count_policy": "video container reports the count; may be unavailable",
                "timestamp_origin": (
                    "frame_index / fps; decoded video frame 0 is time zero (constant-rate timebase)"
                    if self._fps is not None else "unknown; no valid video FPS or explicit override"
                ),
                "stride": stride,
            }
        except BaseException:
            self.close()
            raise

    def __iter__(self) -> Iterator[FramePacket]:
        if self._closed or self._iterated:
            raise RuntimeError("A frame source is single-use and must be open during iteration.")
        self._iterated = True
        index = 0
        emitted = 0
        frame = self._first
        try:
            while frame is not None:
                if self._closed:
                    raise RuntimeError("The frame source was closed during iteration.")
                size = (int(frame.shape[1]), int(frame.shape[0]))
                if size != self._size:
                    raise ValueError(f"Video dimensions changed at source frame {index}.")
                if index % self._stride == 0:
                    rgb = self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)
                    timestamp = index / self._fps if self._fps is not None else None
                    emitted += 1
                    yield FramePacket(index, timestamp, Image.fromarray(rgb), self._name)
                    if self._max_frames is not None and emitted >= self._max_frames:
                        break
                ok, decoded = self._capture.read()
                if not ok or decoded is None:
                    break
                frame = decoded
                index += 1
        finally:
            self.metadata["emitted_frame_count"] = emitted

    def close(self) -> None:
        if not self._closed:
            self._capture.release()
            self._closed = True


@contextmanager
def open_source(
    path: Path,
    stride: int = 1,
    fps: float | None = None,
    max_frames: int | None = None,
):
    """Open a single-use RGB source, closing its video handle on every exit.

    ``stride`` subsamples observations, retaining original numeric/source indices.
    Folder timestamps require explicit FPS and start at its first numeric index.
    Video timestamps use the declared constant-rate timebase, never an invented FPS.
    ``max_frames`` limits the number of emitted observations, not source indices.
    Images in packets are detached RGB Pillow images owned by the caller.
    """
    _positive_integer(stride, "stride")
    _positive_integer(max_frames, "max_frames", optional=True)
    if fps is not None:
        fps = _valid_fps(fps)
        if fps is None:
            raise ValueError("fps must be a finite positive number when supplied.")
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        source = _FolderSource(path, stride, fps, max_frames)
    elif path.is_file():
        source = _VideoSource(path, stride, fps, max_frames)
    else:
        raise ValueError(f"RGB input does not exist: {path}")
    try:
        yield source
    finally:
        source.close()
