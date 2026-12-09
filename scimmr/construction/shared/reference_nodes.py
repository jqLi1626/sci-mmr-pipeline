"""Helpers for reading reference-node identity text and media fields."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_EXTENDED_DATA_FIGURE_LABEL_RE = re.compile(
    r"\bextended\s+data\s+(?:figure|fig\.?)\s*([0-9]+[a-z]?)\b",
    re.IGNORECASE,
)
_EXTENDED_DATA_TABLE_LABEL_RE = re.compile(
    r"\bextended\s+data\s+table\s*([0-9]+[a-z]?)\b",
    re.IGNORECASE,
)
_SUPPLEMENTARY_FIGURE_LABEL_RE = re.compile(
    r"\bsupplementary\s+(?:figure|fig\.?)\s*(s?[0-9]+[a-z]?)\b",
    re.IGNORECASE,
)
_SUPPLEMENTARY_SHORT_FIGURE_LABEL_RE = re.compile(r"\b(?:figure|fig\.?)\s*(s[0-9]+[a-z]?)\b", re.IGNORECASE)
_FIGURE_LABEL_RE = re.compile(r"\b(?:figure|fig\.?)\s*([0-9]+[a-z]?)\b", re.IGNORECASE)
_TABLE_LABEL_RE = re.compile(r"\btable\s*([0-9]+[a-z]?)\b", re.IGNORECASE)


def _normalize_supplementary_label(raw_id: str) -> str:
    cleaned = str(raw_id or "").strip()
    if cleaned[:1].lower() == "s":
        return f"S{cleaned[1:]}"
    return f"S{cleaned}"


def reference_citation_label(node: dict[str, Any]) -> str:
    ref_type = str(node.get("type") or "").strip().lower()
    if ref_type not in {"figure_ref", "table_ref"}:
        return ""
    attrs = node.get("attributes")
    candidates = [
        attrs.get("citation") if isinstance(attrs, dict) else None,
        node.get("citation_hint"),
        node.get("caption_text"),
        node.get("label"),
    ]
    for raw in candidates:
        text = str(raw or "").strip()
        if not text:
            continue
        if ref_type == "figure_ref":
            match = _EXTENDED_DATA_FIGURE_LABEL_RE.search(text)
            if match:
                return f"Extended Data Figure {match.group(1).strip()}"
            match = _SUPPLEMENTARY_FIGURE_LABEL_RE.search(text)
            if match:
                return f"Supplementary Figure {_normalize_supplementary_label(match.group(1))}"
            match = _SUPPLEMENTARY_SHORT_FIGURE_LABEL_RE.search(text)
            if match:
                return f"Supplementary Figure {_normalize_supplementary_label(match.group(1))}"
            match = _FIGURE_LABEL_RE.search(text)
            if match:
                return f"Figure {match.group(1).strip()}"
            continue
        match = _EXTENDED_DATA_TABLE_LABEL_RE.search(text)
        if match:
            return f"Extended Data Table {match.group(1).strip()}"
        match = _TABLE_LABEL_RE.search(text)
        if match:
            return f"Table {match.group(1).strip()}"
    return ""


def reference_display_text(node: dict[str, Any]) -> str:
    for raw in (
        node.get("caption_text"),
        node.get("label"),
        reference_citation_label(node),
    ):
        text = str(raw or "").strip()
        if text:
            return text
    return ""


def reference_media_values(node: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for key in ("media_path", "source_media_paths"):
        values = node.get(key)
        if isinstance(values, list):
            out.extend(str(value).strip() for value in values if str(value).strip())
        elif isinstance(values, str) and values.strip():
            out.append(values.strip())
    deduped: list[str] = []
    seen: set[str] = set()
    for value in out:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def resolve_reference_media_paths(
    node: dict[str, Any],
    *,
    images_dir: Path | None = None,
    base_dir: Path | None = None,
) -> list[Path]:
    resolved: list[Path] = []
    for raw in reference_media_values(node):
        path = Path(raw).expanduser()
        candidates: list[Path] = []
        if path.is_absolute():
            candidates.append(path)
        else:
            if base_dir is not None:
                candidates.append((base_dir / path).resolve())
            if images_dir is not None:
                candidates.append((images_dir / path).resolve())
            candidates.append(path.resolve())
        chosen: Path | None = None
        for candidate in candidates:
            if candidate.is_file():
                chosen = candidate.resolve()
                break
        if chosen is None:
            chosen = candidates[0].resolve() if candidates else None
        if chosen is not None and chosen not in resolved:
            resolved.append(chosen)
    return resolved


__all__ = [
    "reference_citation_label",
    "reference_display_text",
    "reference_media_values",
    "resolve_reference_media_paths",
]
