from __future__ import annotations

"""Prompt assembly helpers shared between the CLI and MCP server."""

import base64
import io
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

from PIL import Image


@dataclass(frozen=True)
class CropBox:
    left: float
    top: float
    right: float
    bottom: float


def build_user_content(
    prompt: str,
    image_path: Path | None,
    crop_box: CropBox | None,
    max_image_size: int | None = None,
) -> List[dict[str, object]] | str:
    if image_path is None:
        return prompt

    data_url = _image_to_data_url(image_path, crop_box, max_image_size)
    content: List[dict[str, object]] = [{"type": "text", "text": prompt}]
    content.append({"type": "image_url", "image_url": {"url": data_url, "detail": "auto"}})
    return content


def parse_crop(values: Sequence[float] | None) -> CropBox | None:
    if values is None:
        return None

    if len(values) != 4:
        raise ValueError("Crop sequence must contain four values: left, top, right, bottom")

    left, top, right, bottom = values
    for name, coordinate in zip(("left", "top", "right", "bottom"), values):
        if not 0.0 <= coordinate <= 1.0:
            raise ValueError(f"Crop {name} must be between 0 and 1, got {coordinate}")

    if left >= right:
        raise ValueError("Crop left must be less than right")
    if top >= bottom:
        raise ValueError("Crop top must be less than bottom")

    return CropBox(left=float(left), top=float(top), right=float(right), bottom=float(bottom))


def flatten_multimodal_response(content: Iterable[dict[str, str]]) -> str:
    parts: List[str] = []
    for item in content:
        if item.get("type") == "text":
            parts.append(item.get("text", ""))
    return "".join(parts)


def _image_to_data_url(
    image_path: Path,
    crop_box: CropBox | None,
    max_image_size: int | None,
) -> str:
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    with Image.open(image_path) as img:
        fmt = (img.format or "PNG").upper()
        mime_type = Image.MIME.get(fmt, mimetypes.types_map.get(f".{fmt.lower()}") or "image/png")
        working = _crop_image(img, crop_box)
        output = _resize_image(working, max_image_size)

    buffer = io.BytesIO()
    output.save(buffer, format=fmt)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _crop_image(img: Image.Image, crop_box: CropBox | None) -> Image.Image:
    if crop_box is None:
        return img

    width, height = img.size
    box = (
        int(round(crop_box.left * width)),
        int(round(crop_box.top * height)),
        int(round(crop_box.right * width)),
        int(round(crop_box.bottom * height)),
    )

    if box[0] == box[2] or box[1] == box[3]:
        raise ValueError("Crop area is empty; adjust the coordinates to span a region")

    return img.crop(box)


def _resize_image(img: Image.Image, max_image_size: int | None) -> Image.Image:
    if max_image_size is None or max_image_size <= 0:
        return img.copy()

    width, height = img.size
    max_dim = max(width, height)
    if max_dim <= max_image_size:
        return img.copy()

    scale = max_image_size / float(max_dim)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    resample = getattr(Image, "Resampling", Image).LANCZOS  # Pillow 10 compatibility
    return img.resize((new_width, new_height), resample=resample)
