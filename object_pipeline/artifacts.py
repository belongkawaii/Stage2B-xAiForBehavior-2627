"""Atomic metadata and object-only previews; no pose or semantic relation fields."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def draw_frame(image, records: list[dict], frame_index: int):
    from PIL import ImageDraw

    painted = image.copy()
    draw = ImageDraw.Draw(painted)
    colors = ("#42e6a4", "#ffbd59", "#73baff", "#ff87b2", "#d0a2ff")
    draw.rectangle((0, 0, min(painted.width, 140), 17), fill="#172337")
    draw.text((4, 2), f"Frame {frame_index}", fill="white")
    for record in records:
        if not record["valid"] or record["bbox"] is None:
            continue
        identifier = record["track_id"]
        number = int(identifier[1:])
        color = colors[(number - 1) % len(colors)]
        x1, y1, x2, y2 = record["bbox"]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        label = f"{identifier} {record['class']} {record['detector_score']:.2f}"
        x, y = max(0, x1), max(18, y1 - 13)
        bounds = draw.textbbox((x, y), label)
        draw.rectangle(bounds, fill="#172337")
        draw.text((x, y), label, fill=color)
    return painted


def save_contact_sheet(path: Path, tiles: list) -> None:
    if not tiles:
        return
    from PIL import Image, ImageOps

    cell = (400, 330)
    columns = min(3, len(tiles))
    sheet = Image.new("RGB", (columns * cell[0], ((len(tiles) + columns - 1) // columns) * cell[1]), "#e9edf2")
    for index, tile in enumerate(tiles):
        fitted = ImageOps.contain(tile, cell)
        x = index % columns * cell[0] + (cell[0] - fitted.width) // 2
        y = index // columns * cell[1] + (cell[1] - fitted.height) // 2
        sheet.paste(fitted, (x, y))
    sheet.save(path)
