"""Shared media helpers for reference images and bbox-based cropping."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from PIL import Image

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def sanitize_filename_part(text: str, *, fallback: str = "item") -> str:
    cleaned = _SAFE_NAME_RE.sub("_", str(text or "").strip()).strip("._")
    return cleaned or fallback


def normalize_bbox(raw: Any) -> list[float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError("bbox must be a list of 4 numbers")
    try:
        x_min, y_min, x_max, y_max = [float(value) for value in raw]
    except (TypeError, ValueError) as exc:
        raise ValueError("bbox must be a list of 4 numbers") from exc
    if not (0.0 <= x_min < x_max <= 1.0 and 0.0 <= y_min < y_max <= 1.0):
        raise ValueError("bbox values must satisfy 0 <= x_min < x_max <= 1 and 0 <= y_min < y_max <= 1")
    return [x_min, y_min, x_max, y_max]


def pixel_bbox_from_normalized(bbox: list[float], *, width: int, height: int) -> list[int]:
    normalized = normalize_bbox(bbox)
    if width <= 0 or height <= 0:
        raise ValueError("image size must be positive")
    x_min, y_min, x_max, y_max = normalized
    left = max(0, min(width - 1, int(math.floor(width * x_min))))
    top = max(0, min(height - 1, int(math.floor(height * y_min))))
    right = max(left + 1, min(width, int(math.ceil(width * x_max))))
    bottom = max(top + 1, min(height, int(math.ceil(height * y_max))))
    return [left, top, right, bottom]


def crop_image_to_path(source_path: Path, *, bbox: list[float], output_path: Path) -> dict[str, Any]:
    resolved_source = source_path.expanduser().resolve()
    if not resolved_source.is_file():
        raise FileNotFoundError(f"image file does not exist: {resolved_source}")
    with Image.open(resolved_source) as image:
        image.load()
        pixel_bbox = pixel_bbox_from_normalized(bbox, width=image.width, height=image.height)
        cropped = image.crop(tuple(pixel_bbox))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cropped.save(output_path)
        return {
            "source_image_path": str(resolved_source),
            "cropped_image_path": str(output_path.resolve()),
            "pixel_bbox": pixel_bbox,
            "image_size": [int(image.width), int(image.height)],
        }


def reference_media_values(node: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for key in ("media_path", "source_media_paths"):
        raw = node.get(key)
        if isinstance(raw, list):
            values.extend(str(item).strip() for item in raw if str(item).strip())
        elif isinstance(raw, str) and raw.strip():
            values.append(raw.strip())
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def resolve_reference_media_paths(
    node: dict[str, Any],
    *,
    base_dir: Path | None = None,
) -> list[Path]:
    resolved: list[Path] = []
    for raw in reference_media_values(node):
        path = Path(raw).expanduser()
        filename = path.name
        candidates: list[Path] = []
        if path.is_absolute():
            candidates.append(path)
        else:
            if base_dir is not None:
                candidates.append((base_dir / path).resolve())
                # fallback: some QA JSONs have media_path pointing to ../reference_media/
                # but actual images live in ../images/ alongside the QA JSON dir.
                images_dir = base_dir.parent / "images"
                if images_dir.is_dir():
                    candidates.append(images_dir / filename)
            candidates.append(path.resolve())
        chosen: Path | None = None
        for candidate in candidates:
            if candidate.is_file():
                chosen = candidate.resolve()
                break
        if chosen is None and candidates:
            chosen = candidates[0]
        if chosen is not None and chosen not in resolved:
            resolved.append(chosen)
    return resolved


__all__ = [
    "crop_image_to_path",
    "normalize_bbox",
    "pixel_bbox_from_normalized",
    "reference_media_values",
    "resolve_reference_media_paths",
    "sanitize_filename_part",
]
