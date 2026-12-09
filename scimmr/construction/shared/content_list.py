"""Flatten MinerU-style ``content_list_v2.json`` for KG extraction."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from scimmr.construction.shared.manual_reference_candidates import load_manual_reference_candidates

def _inline_to_text(parts: Any) -> str:
    if not isinstance(parts, list):
        return ""
    bits: list[str] = []
    for p in parts:
        if not isinstance(p, dict):
            continue
        c = p.get("content")
        if c is None:
            continue
        bits.append(str(c))
    return "".join(bits)

def _title_text(block: dict[str, Any]) -> str:
    content = block.get("content")
    if not isinstance(content, dict):
        return ""
    return _normalize_space(_inline_to_text(content.get("title_content")))


def _paragraph_text(block: dict[str, Any]) -> str:
    content = block.get("content")
    if not isinstance(content, dict):
        return ""
    return _normalize_space(_inline_to_text(content.get("paragraph_content")))


def _list_text(block: dict[str, Any]) -> str:
    content = block.get("content")
    if not isinstance(content, dict):
        return ""
    if str(content.get("list_type") or "").strip().lower() != "text_list":
        return ""
    items: list[str] = []
    for item in content.get("list_items") or []:
        if not isinstance(item, dict):
            continue
        text = _normalize_space(_inline_to_text(item.get("item_content")))
        if text:
            items.append(text)
    return "\n".join(items)


def _equation_text(block: dict[str, Any]) -> str:
    content = block.get("content")
    if not isinstance(content, dict):
        return ""
    text = _normalize_space(str(content.get("math_content") or ""))
    if not text:
        return ""
    return f"[EQUATION] {text}"


def _candidate_placeholder(candidate: dict[str, Any]) -> str:
    candidate_id = str(candidate.get("candidate_id") or "").strip() or "candidate"
    ref_type = str(candidate.get("ref_type") or "").strip() or "reference"
    citation = str(candidate.get("citation_hint") or "").strip()
    caption = _normalize_space(str(candidate.get("caption_text") or ""))
    header = f"[REFERENCE_CANDIDATE {candidate_id} | {ref_type}"
    if citation:
        header += f" | {citation}"
    header += "]"
    return f"{header}\n{caption}" if caption else header


def build_stage1_body_text(
    pages: list[list[dict[str, Any]]],
    reference_candidates: list[dict[str, Any]],
) -> str:
    candidates_by_anchor: dict[tuple[int, int], list[dict[str, Any]]] = {}
    ordered_candidates = sorted(
        [dict(row) for row in reference_candidates if isinstance(row, dict)],
        key=lambda row: (int(row.get("doc_order") or 10**9), str(row.get("candidate_id") or "")),
    )
    for candidate in ordered_candidates:
        page_index = int(candidate.get("page_index") or 0)
        block_index = int(candidate.get("source_block_index") or -1)
        if page_index <= 0 or block_index < 0:
            continue
        candidates_by_anchor.setdefault((page_index, block_index), []).append(candidate)

    parts: list[str] = []
    for page_index, page in enumerate(pages, start=1):
        for block_index, block in enumerate(page):
            block_type = str(block.get("type") or "").strip().lower()

            anchors = candidates_by_anchor.get((page_index, block_index), [])
            if anchors:
                parts.extend(_candidate_placeholder(candidate) for candidate in anchors)

            block_text = ""
            if block_type == "title":
                title_text = _title_text(block)
                if title_text:
                    block_text = f"# {title_text}"
            elif block_type == "paragraph":
                block_text = _paragraph_text(block)
            elif block_type == "list":
                block_text = _list_text(block)
            elif block_type == "equation_interline":
                block_text = _equation_text(block)

            if block_text:
                parts.append(block_text)

    return "\n\n".join(part for part in parts if str(part).strip())


def load_content_list(path: Path) -> list[list[dict[str, Any]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"expected top-level JSON array in {path}")
    pages: list[list[dict[str, Any]]] = []
    for page in raw:
        if isinstance(page, list):
            blocks = [b for b in page if isinstance(b, dict)]
            pages.append(blocks)
        elif isinstance(page, dict):
            pages.append([page])
    return pages


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def build_context_bundle(
    content_list_path: Path,
    *,
    max_chars: int | None = None,
) -> dict[str, Any]:
    pages = load_content_list(content_list_path)
    loaded_manual = load_manual_reference_candidates(content_list_path, pages=pages)
    if loaded_manual is None:
        raise ValueError(
            "manual_reference_candidates/manual_reference_candidates.json is required; "
            "automatic reference candidate extraction has been removed"
        )
    reference_candidates, candidate_warnings = loaded_manual
    body = build_stage1_body_text(pages, reference_candidates)
    truncated = False
    if max_chars is not None and max_chars > 0 and len(body) > max_chars:
        body = body[:max_chars]
        truncated = True
    return {
        "body_text": body,
        "reference_candidates": reference_candidates,
        "truncated": truncated,
        "candidate_warnings": candidate_warnings,
    }
