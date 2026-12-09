"""Manual reference-candidate storage and normalization helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

MANUAL_REFERENCE_DIRNAME = "manual_reference_candidates"
MANUAL_REFERENCE_JSON_NAME = "manual_reference_candidates.json"
MANUAL_REFERENCE_STATE_NAME = "review_state.json"
MANUAL_REFERENCE_MEDIA_DIRNAME = "media"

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


def manual_reference_dir(content_list_path: Path) -> Path:
    return content_list_path.resolve().parent / MANUAL_REFERENCE_DIRNAME


def manual_reference_json_path(content_list_path: Path) -> Path:
    return manual_reference_dir(content_list_path) / MANUAL_REFERENCE_JSON_NAME


def manual_reference_state_path(content_list_path: Path) -> Path:
    return manual_reference_dir(content_list_path) / MANUAL_REFERENCE_STATE_NAME


def manual_reference_media_dir(content_list_path: Path) -> Path:
    return manual_reference_dir(content_list_path) / MANUAL_REFERENCE_MEDIA_DIRNAME


def _candidate_local_media_path(paper_dir: Path, path: Path) -> Path | None:
    parts = list(path.parts)
    try:
        idx = parts.index(MANUAL_REFERENCE_DIRNAME)
    except ValueError:
        return None
    rel_parts = parts[idx:]
    if len(rel_parts) < 3 or rel_parts[1] != MANUAL_REFERENCE_MEDIA_DIRNAME:
        return None
    return paper_dir.resolve().joinpath(*rel_parts)


def resolve_manual_reference_media_path(paper_dir: Path, raw_path: str | Path) -> Path:
    path = Path(str(raw_path or "")).expanduser()
    if not path.is_absolute():
        path = paper_dir / path
    else:
        try:
            path.relative_to(paper_dir.resolve())
        except ValueError:
            local_media_path = _candidate_local_media_path(paper_dir, path)
            if local_media_path is not None and (local_media_path.exists() or not path.exists()):
                path = local_media_path
    return path.resolve()


def serialize_manual_reference_media_path(paper_dir: Path, raw_path: str | Path) -> str:
    path = resolve_manual_reference_media_path(paper_dir, raw_path)
    try:
        return path.relative_to(paper_dir.resolve()).as_posix()
    except ValueError:
        return str(path)


def find_origin_pdf(paper_dir: Path) -> Path | None:
    matches = sorted(paper_dir.glob("*_origin.pdf"))
    if matches:
        return matches[0].resolve()
    origin_pdf = paper_dir / "origin.pdf"
    if origin_pdf.is_file():
        return origin_pdf.resolve()
    return None


def _valid_figure_match(text: str) -> re.Match[str] | None:
    for match in _FIGURE_LABEL_RE.finditer(text):
        prefix = text[max(0, match.start() - 20):match.start()]
        if not re.search(r"(?:extended\s+data|supplementary)\s+$", prefix, flags=re.IGNORECASE):
            return match
    return None


def _normalize_supplementary_label(raw_id: str) -> str:
    cleaned = str(raw_id or "").strip()
    if not cleaned:
        return ""
    if cleaned[:1].lower() == "s":
        return f"S{cleaned[1:]}"
    return f"S{cleaned}"


def extract_citation_hint(caption_text: str, *, ref_type: str = "") -> str | None:
    text = str(caption_text or "").strip()
    if not text:
        return None
    normalized_ref_type = str(ref_type or "").strip().lower()
    if normalized_ref_type == "table_ref":
        extended_table_match = _EXTENDED_DATA_TABLE_LABEL_RE.search(text)
        if extended_table_match:
            return f"Extended Data Table {extended_table_match.group(1).strip()}"
        match = _TABLE_LABEL_RE.search(text)
        return f"Table {match.group(1).strip()}" if match else None
    matches: list[tuple[int, str, re.Match[str]]] = []
    extended_table_match = _EXTENDED_DATA_TABLE_LABEL_RE.search(text)
    if extended_table_match:
        matches.append((extended_table_match.start(), "Extended Data Table", extended_table_match))
    table_match = _TABLE_LABEL_RE.search(text)
    if table_match:
        matches.append((table_match.start(), "Table", table_match))
    extended_match = _EXTENDED_DATA_FIGURE_LABEL_RE.search(text)
    if extended_match:
        matches.append((extended_match.start(), "Extended Data Figure", extended_match))
    supplementary_match = _SUPPLEMENTARY_FIGURE_LABEL_RE.search(text)
    if supplementary_match:
        matches.append((supplementary_match.start(), "Supplementary Figure", supplementary_match))
    supplementary_short_match = _SUPPLEMENTARY_SHORT_FIGURE_LABEL_RE.search(text)
    if supplementary_short_match:
        matches.append((supplementary_short_match.start(), "Supplementary Figure", supplementary_short_match))
    figure_match = _valid_figure_match(text)
    if figure_match:
        matches.append((figure_match.start(), "Figure", figure_match))
    if not matches:
        return None
    _start, label, match = min(matches, key=lambda item: item[0])
    if label == "Supplementary Figure":
        return f"{label} {_normalize_supplementary_label(match.group(1))}"
    return f"{label} {match.group(1).strip()}"


def infer_ref_type_from_citation_hint(citation_hint: str | None, *, fallback: str = "figure_ref") -> str:
    fallback_type = "table_ref" if str(fallback or "").strip().lower() == "table_ref" else "figure_ref"
    hint = str(citation_hint or "").strip()
    if re.match(r"^(?:extended\s+data\s+table|table)\b", hint, flags=re.IGNORECASE):
        return "table_ref"
    if re.match(r"^(?:figure|extended\s+data\s+figure|supplementary\s+figure)\b", hint, flags=re.IGNORECASE):
        return "figure_ref"
    return fallback_type


def review_state_payload(content_list_path: Path) -> dict[str, Any]:
    path = manual_reference_state_path(content_list_path)
    if not path.is_file():
        return {"completed": False}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {"completed": False}
    return {
        "completed": bool(raw.get("completed")),
    }


def save_review_state(content_list_path: Path, *, completed: bool) -> dict[str, Any]:
    path = manual_reference_state_path(content_list_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"completed": bool(completed)}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _normalize_bbox(raw: Any) -> list[float] | None:
    if not isinstance(raw, list) or len(raw) != 4:
        return None
    try:
        left, top, right, bottom = [float(value) for value in raw]
    except (TypeError, ValueError):
        return None
    if right <= left or bottom <= top:
        return None
    return [left, top, right, bottom]


def infer_source_block_index(
    pages: list[list[dict[str, Any]]],
    *,
    page_index: int,
    selected_bbox: list[float] | None,
) -> int:
    if page_index <= 0 or page_index > len(pages):
        return 0
    page = pages[page_index - 1]
    if not page:
        return 0
    if not selected_bbox:
        return max(0, len(page) - 1)

    selected_bottom = float(selected_bbox[3])
    best_index: int | None = None
    best_gap: float | None = None
    for block_index, block in enumerate(page):
        bbox = _normalize_bbox(block.get("bbox"))
        if not bbox:
            continue
        block_top = float(bbox[1])
        if block_top < selected_bottom:
            continue
        gap = block_top - selected_bottom
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best_index = block_index
    if best_index is not None:
        return best_index
    return max(0, len(page) - 1)


def _normalize_candidate_row(
    row: dict[str, Any],
    *,
    pages: list[list[dict[str, Any]]],
    paper_dir: Path,
    fallback_doc_order: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    warnings: list[dict[str, Any]] = []
    raw_ref_type = str(row.get("ref_type") or "").strip() or "figure_ref"
    caption_text = str(row.get("caption_text") or "").strip()
    citation_hint = extract_citation_hint(caption_text)
    ref_type = infer_ref_type_from_citation_hint(citation_hint, fallback=raw_ref_type)
    if not citation_hint:
        warnings.append(
            {
                "reason": "missing_manual_citation_hint",
                "candidate_id": str(row.get("candidate_id") or "").strip() or None,
                "caption_text": caption_text or None,
            }
        )

    source_bboxes = [
        bbox
        for bbox in (_normalize_bbox(item) for item in row.get("source_bboxes") or [])
        if bbox is not None
    ]
    page_index = int(row.get("page_index") or 0)
    if page_index <= 0 and source_bboxes:
        source_pages = [int(page) for page in row.get("source_pages") or [] if int(page) > 0]
        page_index = source_pages[0] if source_pages else 1
    if page_index <= 0:
        page_index = 1

    media_paths: list[str] = []
    for raw_path in row.get("source_media_paths") or []:
        cleaned = str(raw_path or "").strip()
        if not cleaned:
            continue
        media_paths.append(str(resolve_manual_reference_media_path(paper_dir, cleaned)))

    source_block_index = row.get("source_block_index")
    if not isinstance(source_block_index, int) or source_block_index < 0:
        source_block_index = infer_source_block_index(
            pages,
            page_index=page_index,
            selected_bbox=source_bboxes[0] if source_bboxes else None,
        )

    return {
        "candidate_id": str(row.get("candidate_id") or "").strip() or f"manual_cand_{fallback_doc_order:03d}",
        "ref_type": ref_type,
        "citation_hint": citation_hint,
        "caption_text": caption_text or None,
        "page_index": page_index,
        "source_block_index": int(source_block_index),
        "source_pages": [page_index],
        "source_media_paths": media_paths,
        "source_bboxes": source_bboxes[:1],
        "doc_order": int(row.get("doc_order") or fallback_doc_order),
        "note": str(row.get("note") or "").strip() or None,
    }, warnings


def normalize_manual_reference_candidates(
    rows: list[dict[str, Any]],
    *,
    pages: list[list[dict[str, Any]]],
    paper_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    normalized: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        patch, row_warnings = _normalize_candidate_row(
            row,
            pages=pages,
            paper_dir=paper_dir,
            fallback_doc_order=index,
        )
        normalized.append(patch)
        warnings.extend(row_warnings)

    normalized.sort(key=lambda item: (int(item.get("doc_order") or 10**9), str(item.get("candidate_id") or "")))
    for index, row in enumerate(normalized, start=1):
        row["doc_order"] = index
    return normalized, warnings


def load_manual_reference_candidates(
    content_list_path: Path,
    *,
    pages: list[list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    path = manual_reference_json_path(content_list_path)
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"manual reference candidate file must be a JSON array: {path}")
    return normalize_manual_reference_candidates(
        [row for row in raw if isinstance(row, dict)],
        pages=pages,
        paper_dir=content_list_path.resolve().parent,
    )
