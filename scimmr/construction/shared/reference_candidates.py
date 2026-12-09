"""Deterministic on-demand reference candidate extraction and stitching."""

from __future__ import annotations

import logging
import re
import shutil
from statistics import median
from pathlib import Path
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)

_EXTENDED_DATA_FIGURE_LABEL_RE = re.compile(
    r"\bextended\s+data\s+(?:figure|fig\.)\s*([0-9]+[a-z]?)\b",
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
_FIGURE_LABEL_RE = re.compile(r"\b(?:figure|fig\.)\s*([0-9]+[a-z]?)\b", re.IGNORECASE)
_TABLE_LABEL_RE = re.compile(r"\btable\s*([0-9]+[a-z]?)\b", re.IGNORECASE)
_NEXT_PAGE_CAPTION_RE = re.compile(r"\b(?:see\s+)?next\s+page\s+for\s+caption\b", re.IGNORECASE)


def _axis_cluster_index(spans: list[tuple[float, float]], start: float, end: float) -> int | None:
    best_idx: int | None = None
    best_gap: float | None = None
    size = max(1.0, end - start)
    for idx, (cluster_start, cluster_end) in enumerate(spans):
        cluster_size = max(1.0, cluster_end - cluster_start)
        tol = max(8.0, 0.18 * min(size, cluster_size))
        gap = abs(start - cluster_start) + abs(end - cluster_end)
        if abs(start - cluster_start) > tol or abs(end - cluster_end) > tol:
            continue
        if best_gap is None or gap < best_gap:
            best_idx = idx
            best_gap = gap
    return best_idx


def _cluster_axis_spans(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    clusters: list[dict[str, float]] = []
    for start, end in sorted(intervals):
        cluster_idx = _axis_cluster_index(
            [(float(item["start"]), float(item["end"])) for item in clusters],
            float(start),
            float(end),
        )
        if cluster_idx is None:
            clusters.append({"start": float(start), "end": float(end), "count": 1.0})
            continue
        cluster = clusters[cluster_idx]
        count = float(cluster["count"])
        cluster["start"] = (float(cluster["start"]) * count + float(start)) / (count + 1.0)
        cluster["end"] = (float(cluster["end"]) * count + float(end)) / (count + 1.0)
        cluster["count"] = count + 1.0
    return [(float(item["start"]), float(item["end"])) for item in clusters]


def _rectangular_grid_score(boxes: list[list[float]]) -> float:
    if not boxes:
        return 0.0
    if len(boxes) == 1:
        return 1.0
    x_spans = _cluster_axis_spans([(float(box[0]), float(box[2])) for box in boxes])
    y_spans = _cluster_axis_spans([(float(box[1]), float(box[3])) for box in boxes])
    if not x_spans or not y_spans:
        return 0.0
    occupied: set[tuple[int, int]] = set()
    for box in boxes:
        col_idx = _axis_cluster_index(x_spans, float(box[0]), float(box[2]))
        row_idx = _axis_cluster_index(y_spans, float(box[1]), float(box[3]))
        if col_idx is None or row_idx is None:
            return 0.0
        cell = (row_idx, col_idx)
        if cell in occupied:
            return 0.0
        occupied.add(cell)
    return len(occupied) / float(len(x_spans) * len(y_spans))


def _select_rectangular_prefix_len(boxes: list[list[float]]) -> int:
    if len(boxes) < 2:
        return len(boxes)
    if _rectangular_grid_score(boxes) >= 0.999:
        return len(boxes)
    for end in range(len(boxes) - 1, 1, -1):
        prefix = boxes[:end]
        if _rectangular_grid_score(prefix) < 0.999:
            continue
        next_box = boxes[end]
        prefix_min_x = min(float(box[0]) for box in prefix)
        prefix_max_y = max(float(box[3]) for box in prefix)
        widths = [max(1.0, float(box[2]) - float(box[0])) for box in prefix]
        heights = [max(1.0, float(box[3]) - float(box[1])) for box in prefix]
        left_tol = max(24.0, 0.2 * float(median(widths)))
        gap_tol = max(24.0, 0.35 * float(median(heights)))
        if float(next_box[1]) - prefix_max_y < gap_tol:
            continue
        if abs(float(next_box[0]) - prefix_min_x) > left_tol:
            continue
        return end
    return len(boxes)


def _inline_to_text(parts: Any) -> str:
    if not isinstance(parts, list):
        return ""
    bits: list[str] = []
    for item in parts:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if content is None:
            continue
        bits.append(str(content))
    return "".join(bits)


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _normalize_supplementary_label(raw_id: str) -> str:
    cleaned = str(raw_id or "").strip()
    if cleaned[:1].lower() == "s":
        return f"S{cleaned[1:]}"
    return f"S{cleaned}"


def _image_has_alpha(image: Image.Image) -> bool:
    if "A" in image.getbands():
        return True
    return "transparency" in image.info


def _extract_labels(text: str, *, kind: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for label, _start, _end in _reference_label_matches(text, kind=kind):
        key = label.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(label)
    return out


def _caption_segments(text: str, *, kind: str) -> list[tuple[str, str]]:
    raw = str(text or "").strip()
    if not raw:
        return []
    matches = _reference_label_matches(raw, kind=kind)
    if not matches:
        return []
    segments: list[tuple[str, str]] = []
    for idx, (label, start, match_end) in enumerate(matches):
        end = matches[idx + 1][1] if idx + 1 < len(matches) else len(raw)
        seg = raw[start:end].strip()
        segments.append((label, seg or raw))
    return segments


def _reference_label_matches(text: str, *, kind: str) -> list[tuple[str, int, int]]:
    raw = str(text or "")
    if kind == "table":
        matches = [
            (f"Extended Data Table {match.group(1).strip()}", match.start(), match.end())
            for match in _EXTENDED_DATA_TABLE_LABEL_RE.finditer(raw)
        ]
        matches.extend(
            (f"Table {match.group(1).strip()}", match.start(), match.end())
            for match in _TABLE_LABEL_RE.finditer(raw)
            if not re.search(r"extended\s+data\s+$", raw[max(0, match.start() - 20):match.start()], flags=re.IGNORECASE)
        )
        matches.sort(key=lambda item: item[1])
        return matches
    matches: list[tuple[str, int, int]] = [
        (f"Extended Data Figure {match.group(1).strip()}", match.start(), match.end())
        for match in _EXTENDED_DATA_FIGURE_LABEL_RE.finditer(raw)
    ]
    matches.extend(
        (f"Supplementary Figure {_normalize_supplementary_label(match.group(1))}", match.start(), match.end())
        for match in _SUPPLEMENTARY_FIGURE_LABEL_RE.finditer(raw)
    )
    matches.extend(
        (f"Supplementary Figure {_normalize_supplementary_label(match.group(1))}", match.start(), match.end())
        for match in _SUPPLEMENTARY_SHORT_FIGURE_LABEL_RE.finditer(raw)
    )
    for match in _FIGURE_LABEL_RE.finditer(raw):
        prefix = raw[max(0, match.start() - 20):match.start()]
        if re.search(r"(?:extended\s+data|supplementary)\s+$", prefix, flags=re.IGNORECASE):
            continue
        matches.append((f"Figure {match.group(1).strip()}", match.start(), match.end()))
    matches.sort(key=lambda item: item[1])
    return matches


def _resolve_media_path(source_root: Path, rel_path: str) -> str:
    rel = str(rel_path or "").strip()
    if not rel:
        return ""
    return str((source_root / rel).resolve())


def _candidate_warning(
    *,
    reason: str,
    page_index: int,
    block_index: int,
    ref_type: str,
    source_media_paths: list[str],
) -> dict[str, Any]:
    return {
        "reason": reason,
        "page_index": int(page_index),
        "block_index": int(block_index),
        "ref_type": ref_type,
        "source_media_paths": list(source_media_paths),
    }


def _text_block_text(block: dict[str, Any]) -> str:
    content = block.get("content")
    if not isinstance(content, dict):
        return ""
    block_type = str(block.get("type") or "").strip().lower()
    if block_type == "paragraph":
        return _normalize_space(_inline_to_text(content.get("paragraph_content")))
    if block_type == "title":
        return _normalize_space(_inline_to_text(content.get("title_content")))
    return ""


def _image_block_stub(
    block: dict[str, Any],
    *,
    page_index: int,
    block_index: int,
    source_root: Path,
) -> dict[str, Any] | None:
    content = block.get("content")
    if not isinstance(content, dict):
        return None
    source = content.get("image_source") or {}
    rel_path = str(source.get("path") or "").strip() if isinstance(source, dict) else ""
    bbox = block.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        bbox = None
    return {
        "page_index": int(page_index),
        "block_index": int(block_index),
        "rel_path": rel_path,
        "abs_path": _resolve_media_path(source_root, rel_path),
        "bbox": [float(x) for x in bbox] if bbox else None,
        "caption_text": _normalize_space(_inline_to_text(content.get("image_caption"))),
        "footnote_text": _normalize_space(_inline_to_text(content.get("image_footnote"))),
    }


def _table_candidate_from_block(
    block: dict[str, Any],
    *,
    page_index: int,
    block_index: int,
    source_root: Path,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    content = block.get("content")
    if not isinstance(content, dict):
        return None, None
    source = content.get("table_source") or content.get("image_source") or {}
    rel_path = str(source.get("path") or "").strip() if isinstance(source, dict) else ""
    bbox = block.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        bbox = None
    caption_text = _normalize_space(_inline_to_text(content.get("table_caption")))
    if not caption_text:
        warning = _candidate_warning(
            reason="missing_table_caption",
            page_index=page_index,
            block_index=block_index,
            ref_type="table_ref",
            source_media_paths=[_resolve_media_path(source_root, rel_path)] if rel_path else [],
        )
        return None, warning
    labels = _extract_labels(caption_text, kind="table")
    return {
        "ref_type": "table_ref",
        "caption_text": caption_text,
        "citation_hint": labels[0] if labels else None,
        "page_index": int(page_index),
        "source_block_index": int(block_index),
        "source_pages": [int(page_index)],
        "source_media_paths": [_resolve_media_path(source_root, rel_path)] if rel_path else [],
        "source_bboxes": [[float(x) for x in bbox]] if bbox else [],
        "note": None,
        "_order_key": (int(page_index), int(block_index), 0),
    }, None


def _pending_group_seed(items: list[dict[str, Any]]) -> dict[str, Any]:
    first = items[0]
    label_hints: set[str] = set()
    saw_next_page_caption_hint = False
    for item in items:
        for text in (str(item.get("caption_text") or ""), str(item.get("footnote_text") or "")):
            label_hints.update(_extract_labels(text, kind="figure"))
            if _NEXT_PAGE_CAPTION_RE.search(text):
                saw_next_page_caption_hint = True
    return {
        "items": list(items),
        "first_page_index": int(first["page_index"]),
        "first_block_index": int(first["block_index"]),
        "last_page_index": int(items[-1]["page_index"]),
        "label_hints": label_hints,
        "saw_next_page_caption_hint": saw_next_page_caption_hint,
    }


def _pending_group_append(group: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    items = [*group.get("items", []), item]
    patch = _pending_group_seed(items)
    return {
        **group,
        **patch,
    }


def _caption_candidate_from_block(block: dict[str, Any]) -> tuple[str | None, str | None]:
    text = _text_block_text(block)
    if not text:
        return None, None
    matches = _reference_label_matches(text, kind="figure")
    if not matches:
        return None, None
    label, start, _end = matches[0]
    if start > 32:
        return None, None
    return label, text


def _bind_cross_page_caption(
    pending_group: dict[str, Any] | None,
    block: dict[str, Any],
) -> tuple[str | None, str | None]:
    if not pending_group:
        return None, None
    label_hints = set(str(label).strip() for label in pending_group.get("label_hints") or [] if str(label).strip())
    if not label_hints:
        return None, None
    label, caption_text = _caption_candidate_from_block(block)
    if not label or not caption_text:
        return None, None
    if label not in label_hints:
        return None, None
    return label, caption_text


def _build_image_candidates_from_group(
    items: list[dict[str, Any]],
    *,
    caption_text: str,
    footnote_text: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not items:
        return [], []
    page_index = int(items[0]["page_index"])
    block_index = int(items[0]["block_index"])
    abs_paths = [str(item.get("abs_path") or "") for item in items if str(item.get("abs_path") or "").strip()]
    warnings: list[dict[str, Any]] = []
    labels = _extract_labels(caption_text, kind="figure")
    segments = _caption_segments(caption_text, kind="figure")
    if not labels:
        warnings.append(
            _candidate_warning(
                reason="missing_total_figure_caption",
                page_index=page_index,
                block_index=block_index,
                ref_type="figure_ref",
                source_media_paths=abs_paths,
            )
        )
        return [], warnings
    if len(labels) > 1 and len(items) < len(labels):
        warnings.append(
            _candidate_warning(
                reason="ambiguous_multi_label_figure_group",
                page_index=page_index,
                block_index=block_index,
                ref_type="figure_ref",
                source_media_paths=abs_paths,
            )
        )
        return [], warnings

    candidates: list[dict[str, Any]] = []
    if len(labels) <= 1:
        labels = labels[:1]
        segments = segments[:1] if segments else []
        assigned_groups = [list(items)]
    else:
        first_bucket_size = max(1, len(items) - (len(labels) - 1))
        assigned_groups = []
        for idx, _label in enumerate(labels):
            if idx == 0:
                assigned_groups.append(items[:first_bucket_size])
            else:
                assigned_groups.append([items[first_bucket_size + idx - 1]])

    for idx, assigned in enumerate(assigned_groups):
        if not assigned:
            continue
        segment_caption = caption_text
        citation_hint = labels[idx] if idx < len(labels) else None
        if segments and idx < len(segments):
            citation_hint, segment_caption = segments[idx]
        candidate_note = None
        if len(labels) > 1:
            candidate_note = "split_from_multi_label_caption"
        candidates.append(
            {
                "ref_type": "figure_ref",
                "caption_text": str(segment_caption or caption_text).strip(),
                "citation_hint": citation_hint,
                "page_index": page_index,
                "source_block_index": block_index,
                "source_pages": sorted({int(item["page_index"]) for item in assigned}),
                "source_media_paths": [str(item.get("abs_path") or "") for item in assigned if str(item.get("abs_path") or "").strip()],
                "source_bboxes": [item.get("bbox") for item in assigned if isinstance(item.get("bbox"), list)],
                "note": candidate_note,
                "_order_key": (page_index, block_index, idx),
            }
        )
    return candidates, warnings


def extract_reference_candidates(
    pages: list[list[dict[str, Any]]],
    *,
    source_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    pending_group: dict[str, Any] | None = None

    def flush_pending(*, page_index: int) -> None:
        nonlocal pending_group
        if not pending_group:
            return
        warnings.append(
            _candidate_warning(
                reason="missing_total_figure_caption",
                page_index=page_index,
                block_index=int(pending_group.get("first_block_index") or 0),
                ref_type="figure_ref",
                source_media_paths=[
                    str(item.get("abs_path") or "")
                    for item in pending_group.get("items") or []
                    if str(item.get("abs_path") or "").strip()
                ],
            )
        )
        pending_group = None

    for page_index, page in enumerate(pages, start=1):
        if pending_group and int(pending_group.get("last_page_index") or 0) < page_index - 1:
            flush_pending(page_index=int(pending_group.get("last_page_index") or page_index))
        for block_index, block in enumerate(page):
            block_type = str(block.get("type") or "").strip().lower()
            if pending_group and int(pending_group.get("last_page_index") or 0) == page_index - 1:
                label, caption_text = _bind_cross_page_caption(pending_group, block)
                if label and caption_text:
                    group_candidates, group_warnings = _build_image_candidates_from_group(
                        list(pending_group.get("items") or []),
                        caption_text=caption_text,
                        footnote_text="",
                    )
                    candidates.extend(group_candidates)
                    warnings.extend(group_warnings)
                    pending_group = None
                    continue
                if block_type == "image":
                    flush_pending(page_index=int(pending_group.get("last_page_index") or page_index))
            if block_type == "image":
                stub = _image_block_stub(
                    block,
                    page_index=page_index,
                    block_index=block_index,
                    source_root=source_root,
                )
                if not stub:
                    continue
                if pending_group and int(pending_group.get("last_page_index") or 0) == page_index:
                    pending_group = _pending_group_append(pending_group, stub)
                else:
                    pending_group = _pending_group_seed([stub])
                if _extract_labels(stub.get("caption_text") or "", kind="figure"):
                    items = list(pending_group.get("items") or [])
                    boxes = [box for box in (item.get("bbox") for item in items) if isinstance(box, list) and len(box) == 4]
                    split_len = _select_rectangular_prefix_len(boxes)
                    if 1 < split_len < len(items):
                        group_items = items[:split_len]
                        pending_group = _pending_group_seed(items[split_len:])
                    else:
                        group_items = items
                        pending_group = None
                    group_candidates, group_warnings = _build_image_candidates_from_group(
                        group_items,
                        caption_text=str(stub.get("caption_text") or ""),
                        footnote_text=str(stub.get("footnote_text") or ""),
                    )
                    candidates.extend(group_candidates)
                    warnings.extend(group_warnings)
                continue
            if block_type == "table":
                candidate, warning = _table_candidate_from_block(
                    block,
                    page_index=page_index,
                    block_index=block_index,
                    source_root=source_root,
                )
                if candidate:
                    candidates.append(candidate)
                if warning:
                    warnings.append(warning)
        if pending_group and int(pending_group.get("last_page_index") or 0) < page_index:
            flush_pending(page_index=int(pending_group.get("last_page_index") or page_index))

    flush_pending(page_index=len(pages))

    ordered = sorted(candidates, key=lambda item: tuple(item.get("_order_key") or (10**9, 10**9, 10**9)))
    assigned: list[dict[str, Any]] = []
    for index, candidate in enumerate(ordered, start=1):
        patch = {key: value for key, value in candidate.items() if not str(key).startswith("_")}
        patch["candidate_id"] = f"cand_{index:03d}"
        patch["doc_order"] = index
        assigned.append(patch)
    return assigned, warnings


def stitch_reference_candidate(candidate: dict[str, Any], *, output_dir: Path) -> str | None:
    paths = [Path(str(path)).expanduser().resolve() for path in candidate.get("source_media_paths") or [] if str(path).strip()]
    if not paths:
        return None
    candidate_id = str(candidate.get("candidate_id") or "candidate")

    def _copy_single_source(path: Path) -> str:
        if not path.is_file():
            return str(path)
        output_dir.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix or ".png"
        out_path = output_dir / f"{candidate_id}{suffix}"
        if path != out_path:
            shutil.copy2(path, out_path)
        return str(out_path.resolve())

    if len(paths) == 1:
        return _copy_single_source(paths[0])
    boxes = [box for box in candidate.get("source_bboxes") or [] if isinstance(box, list) and len(box) == 4]
    if not boxes or len(paths) != len(boxes):
        return _copy_single_source(paths[0])
    rectangular_prefix_len = _select_rectangular_prefix_len([[float(v) for v in box] for box in boxes])
    if rectangular_prefix_len < len(boxes):
        candidate_id = str(candidate.get("candidate_id") or "candidate")
        logger.warning(
            "candidate %s has non-rectangular trailing boxes; stitching only first %d of %d panels",
            candidate_id,
            rectangular_prefix_len,
            len(boxes),
        )
        boxes = boxes[:rectangular_prefix_len]
        paths = paths[:rectangular_prefix_len]
    min_x = min(float(box[0]) for box in boxes)
    min_y = min(float(box[1]) for box in boxes)
    max_x = max(float(box[2]) for box in boxes)
    max_y = max(float(box[3]) for box in boxes)
    canvas_w = max(1, int(round(max_x - min_x)))
    canvas_h = max(1, int(round(max_y - min_y)))
    canvas_mode = "RGB"
    for path in paths:
        if not path.is_file():
            continue
        with Image.open(path) as probe:
            if _image_has_alpha(probe):
                canvas_mode = "RGBA"
                break
    background = (255, 255, 255, 0) if canvas_mode == "RGBA" else "white"
    canvas = Image.new(canvas_mode, (canvas_w, canvas_h), background)
    for path, box in zip(paths, boxes, strict=False):
        if not path.is_file():
            logger.warning("missing candidate image for stitching: %s", path)
            continue
        with Image.open(path) as source:
            image = source.convert(canvas_mode)
            target_size = (
                max(1, int(round(float(box[2]) - float(box[0])))),
                max(1, int(round(float(box[3]) - float(box[1])))),
            )
            if image.size != target_size:
                image = image.resize(target_size, Image.Resampling.LANCZOS)
            paste_xy = (
                int(round(float(box[0]) - min_x)),
                int(round(float(box[1]) - min_y)),
            )
            if canvas_mode == "RGBA":
                canvas.paste(image, paste_xy, image)
            else:
                canvas.paste(image, paste_xy)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{candidate_id}.png"
    canvas.save(out_path, format="PNG")
    return str(out_path.resolve())


def prepare_reference_candidate_previews(
    candidates: list[dict[str, Any]],
    *,
    output_dir: Path,
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        patch = dict(candidate)
        patch["preview_media_path"] = stitch_reference_candidate(patch, output_dir=output_dir)
        prepared.append(patch)
    return prepared


__all__ = [
    "extract_reference_candidates",
    "prepare_reference_candidate_previews",
    "stitch_reference_candidate",
]
