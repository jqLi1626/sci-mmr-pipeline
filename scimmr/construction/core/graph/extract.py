"""Text-only extraction: claims / evidence / figure links from content_list JSON."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from scimmr.construction.core.graph.normalize import (
    clean_argument_graph_components,
    merge_argument_edges_dedup,
    normalize_argument_graph,
    partition_argument_edges,
    prune_unclaimed_evidence_nodes,
)
from scimmr.construction.core.graph.prompts import (
    build_argument_user_prompt,
    build_reference_evidence_visual_rewrite_prompt,
    build_reference_link_batch_user_prompt,
    build_reference_link_visual_review_prompt,
    build_reference_context_user_prompt,
    format_reference_inventory,
)
from scimmr.construction.prompts.registry import get_graph_prompt_bundle, resolve_discipline, resolve_prompt_profile
from scimmr.construction.schemas.argument_graph import (
    ARGUMENT_GRAPH_JSON_SCHEMA,
    REFERENCE_CONTEXT_CARD_JSON_SCHEMA,
    REFERENCE_EVIDENCE_VISUAL_REWRITE_JSON_SCHEMA,
    REFERENCE_LINK_BATCH_JSON_SCHEMA,
    REFERENCE_LINK_VISUAL_REVIEW_JSON_SCHEMA,
)
from scimmr.construction.shared.config import TEXT_MODEL, VISION_MODEL
from scimmr.construction.shared.content_list import build_context_bundle
from scimmr.construction.shared.json_parse import extract_json_object
from scimmr.construction.shared.llm import (
    build_llm,
    build_multimodal_user_content,
    collect_llm_token_usage,
    invoke_llm,
    invoke_structured_llm,
    message_text,
    summarize_llm_token_usage,
)
from scimmr.construction.shared.reference_candidates import prepare_reference_candidate_previews, stitch_reference_candidate
from scimmr.construction.shared.reference_context import (
    assign_reference_ids,
    build_reference_context_cards,
    filter_reference_inventory,
    hydrate_reference_context_on_nodes,
    sanitize_reference_introduction,
)
from scimmr.construction.shared.reference_nodes import resolve_reference_media_paths

logger = logging.getLogger(__name__)

_MAX_REFERENCE_REBUILD_ATTEMPTS = 2
_REFERENCE_CITATION_RE = re.compile(
    r"\b(extended\s+data\s+(?:fig(?:ure)?|table)|supplementary\s+(?:fig(?:ure)?)|fig(?:ure)?|table)\s*\.?\s*((?:s)?[0-9]+[a-z]?)\b",
    flags=re.IGNORECASE,
)

_LEGACY_EXTRACT_ARTIFACT_NAMES = {
    "argument_graph.stage1_input.txt",
    "argument_graph.raw.txt",
    "reference_link_batch_raw.txt",
    "reference_link_visual_review_raw.txt",
    "resolved_reference_links.json",
    "reference_candidate_warnings.json",
    "selected_reference_context.raw.txt",
    "selected_reference_context_cards.json",
}

_PRUNABLE_NULL_NODE_FIELDS = {
    "caption_text",
    "doc_order",
    "media_path",
    "introduction",
    "note",
    "confidence",
}


def _ensure_node_defaults(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        patch = dict(node)
        patch.setdefault("caption_text", None)
        patch.setdefault("doc_order", None)
        patch.setdefault("media_path", None)
        patch.setdefault("introduction", None)
        patch.setdefault("note", None)
        attrs = patch.get("attributes")
        if not isinstance(attrs, dict):
            attrs = {}
        patch["attributes"] = {
            "citation": attrs.get("citation"),
        }
        patch.setdefault("confidence", None)
        out.append(patch)
    return out


def _prune_null_node_fields(doc: dict[str, Any]) -> dict[str, Any]:
    nodes = doc.get("nodes")
    if not isinstance(nodes, list):
        return doc
    patched_nodes: list[dict[str, Any]] = []
    changed = False
    for node in nodes:
        if not isinstance(node, dict):
            patched_nodes.append(node)
            continue
        patch = dict(node)
        for key in _PRUNABLE_NULL_NODE_FIELDS:
            if patch.get(key) is None and key in patch:
                patch.pop(key, None)
        changed = changed or patch != node
        patched_nodes.append(patch)
    if not changed:
        return doc
    out = dict(doc)
    out["nodes"] = patched_nodes
    return out


def _cleanup_legacy_extract_artifacts(out_dir: Path) -> None:
    for name in _LEGACY_EXTRACT_ARTIFACT_NAMES:
        path = out_dir / name
        if path.is_file():
            path.unlink()
    candidate_preview_dir = out_dir / "candidate_previews"
    if candidate_preview_dir.exists():
        shutil.rmtree(candidate_preview_dir)


def _write_extract_debug_artifacts(
    out_dir: Path,
    *,
    article_id: str,
    content_list_json: Path,
    body_text: str,
    argument_graph_raw: str,
    batch_link_raw: str,
    visual_review_logs: list[str],
    raw_reference_links: list[dict[str, Any]],
    candidate_warnings: list[dict[str, Any]],
    selected_reference_context_raw: str,
    selected_reference_context_cards: list[dict[str, Any]],
    visual_evidence_rewrite_logs: list[str] | None = None,
    visual_evidence_rewrite_stats: dict[str, Any] | None = None,
) -> None:
    debug_payload = {
        "article_id": article_id,
        "content_list_json": str(content_list_json.resolve()),
        "stage1_input": body_text,
        "llm_raw": {
            "argument_graph": argument_graph_raw,
            "reference_link_batch": batch_link_raw or None,
            "reference_link_visual_review": "\n\n".join(visual_review_logs) or None,
            "selected_reference_context": selected_reference_context_raw or None,
        },
        "reference_linking": {
            "resolved_reference_links": raw_reference_links,
            "candidate_warnings": candidate_warnings,
        },
        "visual_evidence_rewrite": {
            "raw_logs": visual_evidence_rewrite_logs,
            "stats": visual_evidence_rewrite_stats,
        },
        "selected_reference_context_cards": selected_reference_context_cards,
    }
    (out_dir / "extract_debug.json").write_text(
        json.dumps(debug_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def extract_argument_graph_raw(
    *,
    article_id: str,
    discipline: str,
    body_text: str,
    references: list[dict[str, str]] | None = None,
    model: str | None = None,
    temperature: float = 0.0,
    prefer_structured: bool = True,
    feedback_text: str = "",
) -> tuple[dict[str, Any], str]:
    llm = build_llm(model or TEXT_MODEL, temperature)
    resolved_discipline = resolve_discipline(discipline)
    argument_system = get_graph_prompt_bundle(resolved_discipline)["ARGUMENT_KG_SYSTEM"]
    inv = format_reference_inventory(references or [], discipline=resolved_discipline)
    user = build_argument_user_prompt(
        article_id=article_id,
        body_text=body_text,
        reference_inventory_lines=inv,
        discipline=resolved_discipline,
    )
    logger.info(
        "argument extract prompt stats | article=%s | body_chars=%d | reference_inventory_chars=%d | user_chars=%d | system_chars=%d",
        article_id,
        len(body_text or ""),
        len(inv),
        len(user),
        len(argument_system),
    )
    messages = [
        SystemMessage(content=argument_system),
        HumanMessage(content=user),
    ]
    cleaned_feedback = str(feedback_text or "").strip()
    if cleaned_feedback:
        messages.append(HumanMessage(content=cleaned_feedback))
    if prefer_structured:
        try:
            structured = invoke_structured_llm(
                llm,
                ARGUMENT_GRAPH_JSON_SCHEMA,
                messages,
                agent="scimmr.construction.argument_extract_structured",
                method="json_schema",
                strict=True,
            )
            parsed = structured.get("parsed")
            if isinstance(parsed, dict):
                raw = str(structured.get("raw_text") or json.dumps(parsed, ensure_ascii=False, indent=2))
                return parsed, raw
            logger.warning("argument extract structured output returned no parsed dict; falling back")
        except Exception as e:
            logger.warning(
                "argument extract structured output failed; falling back to text JSON parse: %s",
                e,
            )
    else:
        logger.info("argument extract structured output disabled; using plain JSON text generation path")

    reply = invoke_llm(llm, messages, agent="scimmr.construction.argument_extract")
    raw = message_text(reply)
    data = extract_json_object(raw)
    return data, str(raw)


def _graph_reference_nodes(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        dict(node)
        for node in data.get("nodes") or []
        if isinstance(node, dict) and str(node.get("type") or "").strip().lower() in {"figure_ref", "table_ref"}
    ]


def _graph_ref_context(
    data: dict[str, Any],
    graph_ref_id: str,
) -> tuple[list[str], list[str]]:
    nodes = {
        str(node.get("id") or "").strip(): node
        for node in data.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "").strip()
    }
    evidence_ids: list[str] = []
    for edge in data.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        if str(edge.get("type") or "").strip().lower() != "proven_by":
            continue
        if str(edge.get("target") or "").strip() != graph_ref_id:
            continue
        source = str(edge.get("source") or "").strip()
        if source and source in nodes and str(nodes[source].get("type") or "").strip().lower() == "evidence":
            evidence_ids.append(source)
    evidence_labels = [
        str(nodes[evidence_id].get("label") or "").strip()
        for evidence_id in evidence_ids
        if str(nodes[evidence_id].get("label") or "").strip()
    ]
    claim_labels: list[str] = []
    for edge in data.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        if str(edge.get("type") or "").strip().lower() != "supported_by":
            continue
        target = str(edge.get("target") or "").strip()
        source = str(edge.get("source") or "").strip()
        if target not in evidence_ids or source not in nodes:
            continue
        if str(nodes[source].get("type") or "").strip().lower() != "claim":
            continue
        label = str(nodes[source].get("label") or "").strip()
        if label and label not in claim_labels:
            claim_labels.append(label)
    return evidence_labels, claim_labels


def _graph_ref_payload(
    data: dict[str, Any],
    graph_ref: dict[str, Any],
) -> dict[str, Any]:
    graph_ref_id = str(graph_ref.get("id") or "").strip()
    ref_type = str(graph_ref.get("type") or "").strip().lower()
    evidence_labels, claim_labels = _graph_ref_context(data, graph_ref_id)
    citation = ""
    attrs = graph_ref.get("attributes")
    if isinstance(attrs, dict):
        citation = str(attrs.get("citation") or "").strip()
    return {
        "graph_ref_id": graph_ref_id,
        "graph_ref_type": ref_type,
        "graph_ref_label": str(graph_ref.get("label") or "").strip(),
        "graph_ref_citation": citation or None,
        "evidence_labels": evidence_labels,
        "claim_labels": claim_labels,
    }


def _default_reference_link(
    graph_ref_id: str,
    rationale: str,
) -> dict[str, Any]:
    return {
        "graph_ref_id": graph_ref_id,
        "matched_candidate_id": None,
        "confidence": "low",
        "rationale": rationale,
        "alternative_candidate_ids": [],
        "needs_visual_disambiguation": False,
    }


def _serialize_path_for_output(raw_path: str | None, *, base_dir: Path | None) -> str | None:
    cleaned = str(raw_path or "").strip()
    if not cleaned:
        return None
    path = Path(cleaned).expanduser()
    if not path.is_absolute():
        return path.as_posix()
    resolved = path.resolve()
    if base_dir is not None:
        try:
            return os.path.relpath(resolved, start=base_dir.resolve()).replace("\\", "/")
        except OSError:
            pass
    return str(resolved)


def _normalize_reference_link_matches(
    graph_ref_nodes: list[dict[str, Any]],
    matches: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id = {
        str(match.get("graph_ref_id") or "").strip(): match
        for match in matches
        if isinstance(match, dict) and str(match.get("graph_ref_id") or "").strip()
    }
    normalized: list[dict[str, Any]] = []
    for graph_ref in graph_ref_nodes:
        graph_ref_id = str(graph_ref.get("id") or "").strip()
        raw = by_id.get(graph_ref_id)
        if not isinstance(raw, dict):
            normalized.append(_default_reference_link(graph_ref_id, "reference_link_batch_missing_result"))
            continue
        normalized.append(
            {
                "graph_ref_id": graph_ref_id,
                "matched_candidate_id": str(raw.get("matched_candidate_id") or "").strip() or None,
                "confidence": str(raw.get("confidence") or "").strip() or "low",
                "rationale": str(raw.get("rationale") or "").strip() or "reference_link_batch_empty_rationale",
                "alternative_candidate_ids": [
                    str(candidate_id).strip()
                    for candidate_id in raw.get("alternative_candidate_ids") or []
                    if str(candidate_id).strip()
                ],
                "needs_visual_disambiguation": bool(raw.get("needs_visual_disambiguation")),
            }
        )
    return normalized


def link_reference_nodes_batch_raw(
    *,
    data: dict[str, Any],
    discipline: str,
    graph_refs: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    model: str | None = None,
    temperature: float = 0.0,
) -> tuple[list[dict[str, Any]], str]:
    if not graph_refs:
        return [], ""
    if not candidates:
        return (
            [_default_reference_link(str(graph_ref.get("id") or "").strip(), "no_candidates_available") for graph_ref in graph_refs],
            "",
        )
    llm = build_llm(model or TEXT_MODEL, temperature)
    batch_system = get_graph_prompt_bundle(resolve_discipline(discipline))["REFERENCE_LINK_BATCH_SYSTEM"]
    payload_graph_refs = [_graph_ref_payload(data, graph_ref) for graph_ref in graph_refs]
    user = build_reference_link_batch_user_prompt(
        graph_refs=payload_graph_refs,
        candidate_rows=candidates,
        discipline=discipline,
    )
    messages = [
        SystemMessage(content=batch_system),
        HumanMessage(content=user),
    ]
    try:
        structured = invoke_structured_llm(
            llm,
            REFERENCE_LINK_BATCH_JSON_SCHEMA,
            messages,
            agent="scimmr.construction.reference_link_batch_structured",
            method="json_schema",
            strict=True,
        )
        parsed = structured.get("parsed")
        if isinstance(parsed, dict) and isinstance(parsed.get("matches"), list):
            raw = str(structured.get("raw_text") or json.dumps(parsed, ensure_ascii=False, indent=2))
            normalized = _normalize_reference_link_matches(graph_refs, parsed.get("matches") or [])
            return _sanitize_reference_links(graph_refs, candidates, normalized), raw
        logger.warning("reference link batch structured output returned no parsed matches; falling back")
    except Exception as exc:
        logger.warning("reference link batch structured output failed; falling back to text JSON parse: %s", exc)
    reply = invoke_llm(llm, messages, agent="scimmr.construction.reference_link_batch")
    raw = message_text(reply)
    parsed = extract_json_object(raw)
    if isinstance(parsed, dict) and isinstance(parsed.get("matches"), list):
        normalized = _normalize_reference_link_matches(graph_refs, parsed.get("matches") or [])
        return _sanitize_reference_links(graph_refs, candidates, normalized), str(raw)
    return (
        [_default_reference_link(str(graph_ref.get("id") or "").strip(), "reference_link_batch_parse_failed") for graph_ref in graph_refs],
        str(raw),
    )


def _reference_link_needs_review(link: dict[str, Any]) -> bool:
    confidence = str(link.get("confidence") or "").strip().lower()
    return bool(
        link.get("needs_visual_disambiguation")
        or not str(link.get("matched_candidate_id") or "").strip()
        or confidence in {"low", "medium"}
    )


def _review_candidates_for_graph_ref(
    graph_ref: dict[str, Any],
    link: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ref_type = str(graph_ref.get("type") or "").strip().lower()
    same_type = [
        dict(row)
        for row in candidates
        if isinstance(row, dict) and str(row.get("ref_type") or "").strip().lower() == ref_type
    ]
    graph_series_keys = _graph_ref_series_keys(graph_ref)
    if graph_series_keys:
        same_series = [row for row in same_type if _candidate_series_keys(row) & graph_series_keys]
        if same_series:
            same_type = same_series
    by_candidate_id = {
        str(row.get("candidate_id") or "").strip(): dict(row)
        for row in same_type
        if str(row.get("candidate_id") or "").strip()
    }
    ordered_ids: list[str] = []
    primary = str(link.get("matched_candidate_id") or "").strip()
    if primary:
        ordered_ids.append(primary)
    for candidate_id in link.get("alternative_candidate_ids") or []:
        cleaned = str(candidate_id).strip()
        if cleaned and cleaned not in ordered_ids:
            ordered_ids.append(cleaned)
    for row in same_type:
        candidate_id = str(row.get("candidate_id") or "").strip()
        if candidate_id and candidate_id not in ordered_ids:
            ordered_ids.append(candidate_id)
        if len(ordered_ids) >= 4:
            break
    return [by_candidate_id[candidate_id] for candidate_id in ordered_ids if candidate_id in by_candidate_id][:4]


def review_reference_link_visual_raw(
    *,
    graph_ref: dict[str, Any],
    data: dict[str, Any],
    discipline: str,
    candidates: list[dict[str, Any]],
    model: str | None = None,
    temperature: float = 0.0,
) -> tuple[dict[str, Any], str]:
    graph_ref_payload = _graph_ref_payload(data, graph_ref)
    graph_ref_id = str(graph_ref_payload.get("graph_ref_id") or "").strip()
    if not candidates:
        return {
            "graph_ref_id": graph_ref_id,
            "matched_candidate_id": None,
            "confidence": "low",
            "rationale": "reference_link_visual_review_no_candidates",
            "reviewed_candidate_ids": [],
        }, ""
    llm = build_llm(model or VISION_MODEL, temperature)
    visual_system = get_graph_prompt_bundle(resolve_discipline(discipline))["REFERENCE_LINK_VISUAL_REVIEW_SYSTEM"]
    prompt = build_reference_link_visual_review_prompt(
        graph_ref=graph_ref_payload,
        candidate_rows=candidates,
        discipline=discipline,
    )
    image_paths = [str(row.get("preview_media_path") or "").strip() for row in candidates if str(row.get("preview_media_path") or "").strip()]
    messages = [
        SystemMessage(content=visual_system),
        HumanMessage(content=build_multimodal_user_content(prompt, image_paths)),
    ]
    try:
        structured = invoke_structured_llm(
            llm,
            REFERENCE_LINK_VISUAL_REVIEW_JSON_SCHEMA,
            messages,
            agent="scimmr.construction.reference_link_visual_review_structured",
            method="json_schema",
            strict=True,
        )
        parsed = structured.get("parsed")
        if isinstance(parsed, dict):
            raw = str(structured.get("raw_text") or json.dumps(parsed, ensure_ascii=False, indent=2))
            return parsed, raw
        logger.warning("reference link visual review structured output returned no parsed dict; falling back")
    except Exception as exc:
        logger.warning("reference link visual review structured output failed; falling back to text JSON parse: %s", exc)
    reply = invoke_llm(llm, messages, agent="scimmr.construction.reference_link_visual_review")
    raw = message_text(reply)
    parsed = extract_json_object(raw)
    if isinstance(parsed, dict):
        return parsed, str(raw)
    return {
        "graph_ref_id": graph_ref_id,
        "matched_candidate_id": None,
        "confidence": "low",
        "rationale": "reference_link_visual_review_parse_failed",
        "reviewed_candidate_ids": [str(row.get("candidate_id") or "").strip() for row in candidates if str(row.get("candidate_id") or "").strip()],
    }, str(raw)


def _merged_reference_note(notes: list[str]) -> str | None:
    deduped: list[str] = []
    for note in notes:
        cleaned = str(note or "").strip()
        if cleaned and cleaned not in deduped:
            deduped.append(cleaned)
    return "; ".join(deduped) if deduped else None


def _reference_series_keys(text: str) -> set[str]:
    keys: set[str] = set()
    for raw_kind, raw_id in _REFERENCE_CITATION_RE.findall(str(text or "")):
        kind = str(raw_kind or "").strip().lower()
        ref_id = str(raw_id or "").strip().lower()
        number_match = re.match(r"([0-9]+)", ref_id)
        if not number_match:
            continue
        if kind.startswith("extended") and "table" in kind:
            ref_kind = "extended_data_table"
        elif kind.startswith("table"):
            ref_kind = "table"
        elif kind.startswith("extended"):
            ref_kind = "extended_data_figure"
        elif kind.startswith("supplementary"):
            ref_kind = "supplementary_figure"
        else:
            ref_kind = "figure"
        keys.add(f"{ref_kind}:{number_match.group(1)}")
    return keys


def _normalized_reference_citation_label(text: str) -> str:
    for raw_kind, raw_id in _REFERENCE_CITATION_RE.findall(str(text or "")):
        kind = str(raw_kind or "").strip().lower()
        ref_id = str(raw_id or "").strip()
        if not ref_id:
            continue
        if kind.startswith("extended") and "table" in kind:
            return f"Extended Data Table {ref_id}"
        if kind.startswith("table"):
            return f"Table {ref_id}"
        if kind.startswith("extended"):
            return f"Extended Data Figure {ref_id}"
        if kind.startswith("supplementary"):
            return f"Supplementary Figure {ref_id.upper() if ref_id[:1].lower() == 's' else f'S{ref_id}'}"
        return f"Figure {ref_id}"
    return ""


def _graph_ref_series_keys(graph_ref: dict[str, Any]) -> set[str]:
    attrs = graph_ref.get("attributes")
    citation = str(attrs.get("citation") or "").strip() if isinstance(attrs, dict) else ""
    return _reference_series_keys(citation)


def _candidate_series_keys(candidate: dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    keys.update(_reference_series_keys(str(candidate.get("citation_hint") or "")))
    keys.update(_reference_series_keys(str(candidate.get("caption_text") or "")))
    return keys


def _reference_series_conflict(graph_ref: dict[str, Any], candidate: dict[str, Any]) -> bool:
    graph_keys = _graph_ref_series_keys(graph_ref)
    candidate_keys = _candidate_series_keys(candidate)
    return bool(graph_keys and candidate_keys and graph_keys.isdisjoint(candidate_keys))


def _sanitize_reference_links(
    graph_refs: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    links: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    graph_ref_by_id = {
        str(graph_ref.get("id") or "").strip(): graph_ref
        for graph_ref in graph_refs
        if isinstance(graph_ref, dict) and str(graph_ref.get("id") or "").strip()
    }
    candidate_by_id = {
        str(candidate.get("candidate_id") or "").strip(): candidate
        for candidate in candidates
        if isinstance(candidate, dict) and str(candidate.get("candidate_id") or "").strip()
    }
    sanitized: list[dict[str, Any]] = []
    for link in links:
        patch = dict(link)
        graph_ref_id = str(patch.get("graph_ref_id") or "").strip()
        matched_candidate_id = str(patch.get("matched_candidate_id") or "").strip()
        graph_ref = graph_ref_by_id.get(graph_ref_id)
        candidate = candidate_by_id.get(matched_candidate_id)
        if graph_ref and candidate and _reference_series_conflict(graph_ref, candidate):
            alternative_ids = [
                matched_candidate_id,
                *[
                    str(candidate_id).strip()
                    for candidate_id in patch.get("alternative_candidate_ids") or []
                    if str(candidate_id).strip() and str(candidate_id).strip() != matched_candidate_id
                ],
            ]
            patch["matched_candidate_id"] = None
            patch["confidence"] = "low"
            patch["needs_visual_disambiguation"] = True
            patch["alternative_candidate_ids"] = alternative_ids
            rationale = str(patch.get("rationale") or "").strip()
            suffix = "candidate citation family conflicts with explicit graph ref citation"
            patch["rationale"] = f"{rationale}; {suffix}" if rationale else suffix
        sanitized.append(patch)
    return sanitized


def _apply_reference_resolution(
    data: dict[str, Any],
    *,
    resolved_rows: list[dict[str, Any]],
    graph_ref_links: list[dict[str, Any]],
    base_dir: Path | None = None,
) -> dict[str, Any]:
    node_by_id = {
        str(node.get("id") or "").strip(): dict(node)
        for node in data.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "").strip()
    }
    candidate_to_reference_id = {
        str(row.get("candidate_id") or "").strip(): str(row.get("reference_id") or "").strip()
        for row in resolved_rows
        if isinstance(row, dict) and str(row.get("candidate_id") or "").strip() and str(row.get("reference_id") or "").strip()
    }
    old_to_final: dict[str, str] = {}
    for row in graph_ref_links:
        if not isinstance(row, dict):
            continue
        graph_ref_id = str(row.get("graph_ref_id") or "").strip()
        candidate_id = str(row.get("matched_candidate_id") or "").strip()
        final_id = candidate_to_reference_id.get(candidate_id)
        if graph_ref_id and final_id:
            old_to_final[graph_ref_id] = final_id

    merged_ref_nodes: list[dict[str, Any]] = []
    for resolved in resolved_rows:
        reference_id = str(resolved.get("reference_id") or "").strip()
        if not reference_id:
            continue
        linked_old_ids = [
            str(row.get("graph_ref_id") or "").strip()
            for row in graph_ref_links
            if isinstance(row, dict)
            and str(row.get("matched_candidate_id") or "").strip() == str(resolved.get("candidate_id") or "").strip()
            and str(row.get("graph_ref_id") or "").strip()
        ]
        linked_nodes = [node_by_id[node_id] for node_id in linked_old_ids if node_id in node_by_id]
        if not linked_nodes:
            continue
        primary = max(linked_nodes, key=lambda node: len(str(node.get("label") or "")))
        patch = dict(primary)
        patch["id"] = reference_id
        patch["caption_text"] = str(resolved.get("caption_text") or "").strip() or None
        patch["doc_order"] = int(resolved.get("doc_order") or 0) or None
        patch["media_path"] = _serialize_path_for_output(
            str(resolved.get("media_path") or "").strip() or None,
            base_dir=base_dir,
        )
        patch["note"] = _merged_reference_note(
            [str(primary.get("note") or "").strip(), str(resolved.get("note") or "").strip()]
            + [f"merged_from={','.join(linked_old_ids)}" if len(linked_old_ids) > 1 else ""]
        )
        attrs = dict(patch.get("attributes") or {})
        resolved_citation = str(resolved.get("citation_hint") or resolved.get("paper_label") or "").strip()
        if not resolved_citation:
            resolved_citation = _normalized_reference_citation_label(str(resolved.get("caption_text") or ""))
        if resolved_citation:
            attrs["citation"] = resolved_citation
        patch["attributes"] = attrs
        merged_ref_nodes.append(patch)

    kept_nodes: list[dict[str, Any]] = []
    for node in data.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        node_id = str(node.get("id") or "").strip()
        node_type = str(node.get("type") or "").strip().lower()
        if node_type not in {"figure_ref", "table_ref"}:
            kept_nodes.append(dict(node))
            continue
        if node_id in old_to_final:
            continue
        patch = dict(node)
        patch.setdefault("caption_text", None)
        patch.setdefault("doc_order", None)
        patch.setdefault("media_path", None)
        existing_note = str(patch.get("note") or "").strip()
        patch["note"] = f"{existing_note}; unlinked_reference".strip("; ") if existing_note else "unlinked_reference"
        kept_nodes.append(patch)
    kept_nodes.extend(merged_ref_nodes)

    patched_edges: list[dict[str, Any]] = []
    for edge in data.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        patch = dict(edge)
        source = str(patch.get("source") or "").strip()
        target = str(patch.get("target") or "").strip()
        if source in old_to_final:
            patch["source"] = old_to_final[source]
        if target in old_to_final:
            patch["target"] = old_to_final[target]
        patched_edges.append(patch)
    return {
        **data,
        "nodes": _ensure_node_defaults(kept_nodes),
        "edges": merge_argument_edges_dedup(patched_edges, []),
    }


def _claim_labels_for_evidence(data: dict[str, Any], evidence_id: str) -> list[str]:
    nodes = {
        str(node.get("id") or "").strip(): node
        for node in data.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "").strip()
    }
    labels: list[str] = []
    for edge in data.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        if str(edge.get("type") or "").strip().lower() != "supported_by":
            continue
        if str(edge.get("target") or "").strip() != evidence_id:
            continue
        source = str(edge.get("source") or "").strip()
        node = nodes.get(source)
        if not node or str(node.get("type") or "").strip().lower() != "claim":
            continue
        label = str(node.get("label") or "").strip()
        if label and label not in labels:
            labels.append(label)
    return labels


def _evidence_ref_edges(data: dict[str, Any]) -> dict[str, list[str]]:
    nodes = {
        str(node.get("id") or "").strip(): node
        for node in data.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "").strip()
    }
    out: dict[str, list[str]] = {}
    for edge in data.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        if str(edge.get("type") or "").strip().lower() != "proven_by":
            continue
        source = str(edge.get("source") or "").strip()
        target = str(edge.get("target") or "").strip()
        target_type = str(nodes.get(target, {}).get("type") or "").strip().lower()
        if source and target and target_type in {"figure_ref", "table_ref"}:
            out.setdefault(source, []).append(target)
    return out


def _rewrite_status(raw: Any) -> str:
    status = str(raw or "").strip().lower()
    if status in {"supported", "weak", "unsupported", "ambiguous"}:
        return status
    return "ambiguous"


def rewrite_reference_evidence_visual_raw(
    *,
    reference_node: dict[str, Any],
    evidence_rows: list[dict[str, Any]],
    discipline: str,
    model: str | None = None,
    temperature: float = 0.0,
    base_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], str]:
    if not evidence_rows:
        return [], ""
    llm = build_llm(model or VISION_MODEL, temperature)
    visual_system = get_graph_prompt_bundle(resolve_discipline(discipline))["REFERENCE_EVIDENCE_VISUAL_REWRITE_SYSTEM"]
    prompt = build_reference_evidence_visual_rewrite_prompt(
        reference_node=reference_node,
        evidence_rows=evidence_rows,
        discipline=discipline,
    )
    image_paths = [
        str(path)
        for path in resolve_reference_media_paths(reference_node, base_dir=base_dir)
    ]
    messages = [
        SystemMessage(content=visual_system),
        HumanMessage(content=build_multimodal_user_content(prompt, image_paths)),
    ]
    try:
        structured = invoke_structured_llm(
            llm,
            REFERENCE_EVIDENCE_VISUAL_REWRITE_JSON_SCHEMA,
            messages,
            agent="scimmr.construction.reference_evidence_visual_rewrite_structured",
            method="json_schema",
            strict=True,
        )
        parsed = structured.get("parsed")
        if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
            raw = str(structured.get("raw_text") or json.dumps(parsed, ensure_ascii=False, indent=2))
            return [item for item in parsed.get("items") or [] if isinstance(item, dict)], raw
        logger.warning("reference evidence visual rewrite structured output returned no parsed items; falling back")
    except Exception as exc:
        logger.warning("reference evidence visual rewrite structured output failed; falling back to text JSON parse: %s", exc)
    reply = invoke_llm(llm, messages, agent="scimmr.construction.reference_evidence_visual_rewrite")
    raw = message_text(reply)
    parsed = extract_json_object(raw)
    if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
        return [item for item in parsed.get("items") or [] if isinstance(item, dict)], str(raw)
    return [], str(raw)


def _rewrite_evidence_with_visual_references(
    data: dict[str, Any],
    *,
    discipline: str,
    model: str | None,
    base_dir: Path | None = None,
) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    nodes = [dict(node) for node in data.get("nodes") or [] if isinstance(node, dict)]
    edges = [dict(edge) for edge in data.get("edges") or [] if isinstance(edge, dict)]
    node_by_id = {
        str(node.get("id") or "").strip(): node
        for node in nodes
        if str(node.get("id") or "").strip()
    }
    evidence_to_refs = _evidence_ref_edges({**data, "nodes": nodes, "edges": edges})
    evidence_by_ref: dict[str, list[dict[str, Any]]] = {}
    for evidence_id, ref_ids in evidence_to_refs.items():
        evidence = node_by_id.get(evidence_id)
        if not evidence or str(evidence.get("type") or "").strip().lower() != "evidence":
            continue
        current_ref_id = ref_ids[0] if ref_ids else ""
        if not current_ref_id:
            continue
        original_label = str(evidence.get("original_label") or evidence.get("label") or "").strip()
        evidence["original_label"] = original_label
        evidence_by_ref.setdefault(current_ref_id, []).append(
            {
                "evidence_id": evidence_id,
                "original_evidence_text": original_label,
                "parent_claim_labels": _claim_labels_for_evidence({**data, "nodes": nodes, "edges": edges}, evidence_id),
                "candidate_ref_ids": ref_ids[:1],
            }
        )

    raw_logs: list[str] = []
    stats = {
        "total_evidence": sum(len(rows) for rows in evidence_by_ref.values()),
        "supported": 0,
        "weak": 0,
        "unsupported": 0,
        "ambiguous": 0,
        "rewrite_calls": 0,
    }
    rewrite_by_evidence: dict[str, dict[str, Any]] = {}
    for ref_id, evidence_rows in evidence_by_ref.items():
        ref_node = node_by_id.get(ref_id)
        if not ref_node:
            continue
        results, raw = rewrite_reference_evidence_visual_raw(
            reference_node=ref_node,
            evidence_rows=evidence_rows,
            discipline=discipline,
            model=model,
            base_dir=base_dir,
        )
        stats["rewrite_calls"] += 1
        if raw.strip():
            raw_logs.append(f"## {ref_id}\n{raw.strip()}")
        allowed_ref_ids = {ref_id}
        for item in results:
            evidence_id = str(item.get("evidence_id") or "").strip()
            if not evidence_id or evidence_id not in node_by_id:
                continue
            selected_ref_id = str(item.get("selected_ref_id") or "").strip()
            if selected_ref_id not in allowed_ref_ids:
                selected_ref_id = ref_id
                item = {**item, "support_status": "ambiguous"}
            rewrite_by_evidence[evidence_id] = {**item, "selected_ref_id": selected_ref_id}

    for evidence_id, ref_ids in evidence_to_refs.items():
        evidence = node_by_id.get(evidence_id)
        if not evidence:
            continue
        current_ref_id = ref_ids[0] if ref_ids else ""
        result = rewrite_by_evidence.get(evidence_id)
        if not result:
            evidence["visual_support_status"] = "ambiguous"
            evidence["visual_evidence_text"] = ""
            stats["ambiguous"] += 1
            continue
        status = _rewrite_status(result.get("support_status"))
        stats[status] = int(stats.get(status) or 0) + 1
        selected_ref_id = str(result.get("selected_ref_id") or current_ref_id or "").strip()
        evidence["visual_support_status"] = status
        evidence["visual_evidence_text"] = str(result.get("visual_evidence_text") or "").strip()
        if selected_ref_id and selected_ref_id != current_ref_id:
            for edge in edges:
                if (
                    str(edge.get("type") or "").strip().lower() == "proven_by"
                    and str(edge.get("source") or "").strip() == evidence_id
                    and str(edge.get("target") or "").strip() == current_ref_id
                ):
                    edge["target"] = selected_ref_id
                    break

    patched_nodes = [node_by_id.get(str(node.get("id") or "").strip(), node) for node in nodes]
    out = dict(data)
    out["nodes"] = patched_nodes
    out["edges"] = merge_argument_edges_dedup(edges, [])
    out.setdefault("meta", {})["visual_evidence_rewrite"] = stats
    return out, raw_logs, stats


def _selected_reference_ids_from_doc(doc: dict[str, Any]) -> list[str]:
    selected: list[str] = []
    node_by_id = {
        str(node.get("id") or "").strip(): node
        for node in doc.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "").strip()
    }
    for edge in doc.get("edges") or []:
        if not isinstance(edge, dict):
            continue
        if str(edge.get("type") or "").strip().lower() != "proven_by":
            continue
        target = str(edge.get("target") or "").strip()
        if (
            target
            and target in node_by_id
            and str(node_by_id[target].get("type") or "").strip().lower() in {"figure_ref", "table_ref"}
            and target not in selected
        ):
            selected.append(target)
    return selected


def _reference_citation_keys(text: str) -> set[str]:
    keys: set[str] = set()
    for raw_kind, raw_id in _REFERENCE_CITATION_RE.findall(str(text or "")):
        kind = str(raw_kind or "").strip().lower()
        ref_id = str(raw_id or "").strip().lower()
        if not ref_id:
            continue
        if kind.startswith("extended") and "table" in kind:
            ref_kind = "extended_data_table"
        elif kind.startswith("table"):
            ref_kind = "table"
        elif kind.startswith("extended"):
            ref_kind = "extended_data_figure"
        else:
            ref_kind = "figure"
        keys.add(f"{ref_kind}:{ref_id}")
    return keys


def _candidate_reference_feedback_lines(candidate_rows: list[dict[str, Any]], *, limit: int = 20) -> list[str]:
    lines: list[str] = []
    for row in candidate_rows[:limit]:
        if not isinstance(row, dict):
            continue
        ref_type = str(row.get("ref_type") or "").strip() or "reference"
        citation_hint = str(row.get("citation_hint") or "").strip() or "(no citation hint)"
        caption = str(row.get("caption_text") or "").strip().replace("\n", " ")
        if len(caption) > 180:
            caption = caption[:177] + "..."
        lines.append(f"- {citation_hint} | {ref_type} | {caption or '(no caption)'}")
    if len(candidate_rows) > limit:
        lines.append(f"- ... ({len(candidate_rows) - limit} more candidates omitted)")
    return lines


def _build_reference_rebuild_feedback(
    *,
    data: dict[str, Any],
    graph_ref_links: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    body_text: str,
    qualification_failures: list[str] | None = None,
) -> str:
    graph_ref_by_id = {
        str(node.get("id") or "").strip(): node
        for node in data.get("nodes") or []
        if isinstance(node, dict) and str(node.get("type") or "").strip().lower() in {"figure_ref", "table_ref"}
    }
    body_keys = _reference_citation_keys(body_text)
    candidate_keys: set[str] = set()
    for row in candidate_rows:
        if not isinstance(row, dict):
            continue
        candidate_keys.update(_reference_citation_keys(str(row.get("citation_hint") or "")))
        candidate_keys.update(_reference_citation_keys(str(row.get("caption_text") or "")))

    unresolved_refs: list[dict[str, str]] = []
    suspicious_refs: list[dict[str, str]] = []
    unresolved_keys: set[str] = set()
    for link in graph_ref_links:
        if not isinstance(link, dict) or str(link.get("matched_candidate_id") or "").strip():
            continue
        graph_ref_id = str(link.get("graph_ref_id") or "").strip()
        graph_ref = graph_ref_by_id.get(graph_ref_id)
        if not graph_ref:
            continue
        attrs = graph_ref.get("attributes")
        citation = str(attrs.get("citation") or "").strip() if isinstance(attrs, dict) else ""
        citation_keys = _reference_citation_keys(citation)
        unresolved_keys.update(citation_keys)
        row = {
            "graph_ref_id": graph_ref_id,
            "citation": citation or "(no citation)",
            "label": str(graph_ref.get("label") or "").strip(),
        }
        unresolved_refs.append(row)
        if citation_keys and citation_keys.isdisjoint(body_keys) and citation_keys.isdisjoint(candidate_keys):
            suspicious_refs.append(row)

    if not unresolved_refs:
        unresolved_section = "- (none)"
    else:
        unresolved_section = "\n".join(
            f"- {row['graph_ref_id']}: citation={row['citation']} | {row['label']}"
            for row in unresolved_refs
        )

    suspicious_evidence_lines: list[str] = []
    for node in data.get("nodes") or []:
        if not isinstance(node, dict) or str(node.get("type") or "").strip().lower() != "evidence":
            continue
        attrs = node.get("attributes")
        citation = str(attrs.get("citation") or "").strip() if isinstance(attrs, dict) else ""
        citation_keys = _reference_citation_keys(citation)
        if not citation_keys or citation_keys.isdisjoint(unresolved_keys):
            continue
        label = str(node.get("label") or "").strip().replace("\n", " ")
        if len(label) > 220:
            label = label[:217] + "..."
        suspicious_evidence_lines.append(f"- {node.get('id')}: citation={citation} | {label}")

    candidate_lines = _candidate_reference_feedback_lines(candidate_rows)
    evidence_block = "\n".join(suspicious_evidence_lines) if suspicious_evidence_lines else "- (none listed)"
    candidate_block = "\n".join(candidate_lines) if candidate_lines else "- (no parsed reference candidates)"
    suspicious_block = (
        "\n".join(
            f"- {row['graph_ref_id']}: citation={row['citation']} | {row['label']}"
            for row in suspicious_refs
        )
        if suspicious_refs
        else "- (all unresolved refs may still exist in the paper, but they were not linked to any real parsed candidate)"
    )
    qualification_block = (
        "\n".join(f"- {item}" for item in qualification_failures or [] if str(item).strip())
        or "- unresolved figure/table refs remain after reference linking"
    )
    return (
        "Feedback from the previous graph draft:\n"
        "The graph is NOT acceptable yet because it fails structural qualification.\n"
        "Correctness comes first: rebuild a graph that is faithful to the paper even if that means removing unsupported claims, evidence, or references.\n"
        "Do not preserve an incorrect structure just to satisfy the previous draft's shape.\n"
        "Rebuild the FULL argument graph from scratch rather than patching the old JSON.\n\n"
        "Structural qualification failures detected in the previous draft:\n"
        f"{qualification_block}\n\n"
        "Currently unresolved draft refs:\n"
        f"{unresolved_section}\n\n"
        "Refs that look unsupported by both the paper text and the parsed candidate inventory:\n"
        f"{suspicious_block}\n\n"
        "Evidence nodes tied to those unsupported citations:\n"
        f"{evidence_block}\n\n"
        "Parsed reference candidates actually available from the paper:\n"
        f"{candidate_block}\n\n"
        "Hard constraints for this retry:\n"
        "- The rebuilt graph must be structurally correct before considering coverage or salvage of previous content.\n"
        "- The rebuilt graph is valid only if EVERY figure_ref/table_ref node can be linked to a real parsed candidate.\n"
        "- Every evidence node must have at least one proven_by edge to figure_ref/table_ref/established_basis.\n"
        "- Every evidence node must have exactly one figure_ref/table_ref proof anchor.\n"
        "- Do not keep any claim or evidence whose required proof structure cannot be grounded correctly.\n"
        "- Only create figure_ref/table_ref nodes whose citation is explicitly supported by the paper text or the parsed candidate list above.\n"
        "- If a previous draft invented Table/Figure numbers that are not supported, remove those refs and remove or rewrite the affected evidence instead of inventing proof anchors.\n"
        "- If an observation cannot be anchored to a real figure/table candidate, do not keep it as evidence.\n"
        "- Return a fresh complete JSON graph that obeys the original schema."
    )


def _graph_qualification_failures(data: dict[str, Any]) -> list[str]:
    nodes, edges, node_by_id_pre = clean_argument_graph_components(
        data.get("nodes"),
        data.get("edges"),
    )
    _, invalid_edges, invalid_stats = partition_argument_edges(edges, node_by_id_pre)
    failures: list[str] = []
    invalid_supported = int(invalid_stats.get("invalid_supported_by_edges") or 0)
    if invalid_supported > 0:
        failures.append(
            f"{invalid_supported} supported_by edge(s) violate claim -> evidence|claim|established_basis"
        )
    invalid_proven = int(invalid_stats.get("invalid_proven_by_edges") or 0)
    if invalid_proven > 0:
        failures.append(
            f"{invalid_proven} proven_by edge(s) violate evidence -> figure_ref|table_ref|established_basis or evidence ref-atomicity"
        )
    invalid_other = int(invalid_stats.get("invalid_other_edges") or 0)
    if invalid_other > 0:
        failures.append(f"{invalid_other} edge(s) use unsupported types or missing endpoints")
    for item in invalid_edges[:8]:
        edge = item.get("edge") or {}
        failures.append(
            "invalid edge: "
            f"{edge.get('source')} -[{edge.get('type')}]-> {edge.get('target')} "
            f"(reason={item.get('reason')})"
        )

    normalized = normalize_argument_graph(
        data,
        article_id="__qualification__",
        content_list_path="__qualification__",
        text_truncated=False,
        body_char_count=0,
        reference_inventory_count=0,
        max_chars_applied=None,
    )
    meta = normalized.get("meta") or {}
    miss = int(meta.get("evidence_missing_proven_by") or 0)
    if miss > 0:
        failures.append(
            f"{miss} evidence node(s) have no proven_by edge to figure_ref/table_ref/established_basis"
        )
    miss_ref = int(meta.get("evidence_missing_ref_proven_by") or 0)
    if miss_ref > 0:
        failures.append(
            f"{miss_ref} evidence node(s) do not have exactly one figure_ref/table_ref proof anchor"
        )
    multi_ref = int(meta.get("evidence_multiple_ref_proven_by") or 0)
    if multi_ref > 0:
        failures.append(
            f"{multi_ref} evidence node(s) point to multiple figure_ref/table_ref anchors"
        )
    bad = int(meta.get("evidence_proven_by_non_figure_non_table_non_established") or 0)
    if bad > 0:
        failures.append(
            f"{bad} evidence node(s) have proven_by targets outside figure_ref/table_ref/established_basis"
        )
    return failures


def _resolve_graph_references(
    *,
    data: dict[str, Any],
    discipline: str,
    candidate_rows: list[dict[str, Any]],
    reference_media_dir: Path,
    model: str | None,
) -> tuple[list[dict[str, Any]], str, list[str], list[dict[str, Any]]]:
    if reference_media_dir.exists():
        shutil.rmtree(reference_media_dir)
    with tempfile.TemporaryDirectory(prefix="scimmr.construction_candidate_previews_") as preview_tmpdir:
        preview_dir = Path(preview_tmpdir)
        prepared_candidates = prepare_reference_candidate_previews(candidate_rows, output_dir=preview_dir)
        graph_ref_nodes = _graph_reference_nodes(data)
        raw_reference_links, batch_link_raw = link_reference_nodes_batch_raw(
            data=data,
            discipline=discipline,
            graph_refs=graph_ref_nodes,
            candidates=prepared_candidates,
            model=model,
        )
        graph_ref_by_id = {
            str(graph_ref.get("id") or "").strip(): graph_ref
            for graph_ref in graph_ref_nodes
            if str(graph_ref.get("id") or "").strip()
        }
        visual_review_logs: list[str] = []
        for link in raw_reference_links:
            graph_ref_id = str(link.get("graph_ref_id") or "").strip()
            graph_ref = graph_ref_by_id.get(graph_ref_id)
            if not graph_ref or not _reference_link_needs_review(link):
                continue
            review_candidates = _review_candidates_for_graph_ref(graph_ref, link, prepared_candidates)
            if not review_candidates:
                continue
            if not any(str(candidate.get("preview_media_path") or "").strip() for candidate in review_candidates):
                continue
            review_result, review_raw = review_reference_link_visual_raw(
                graph_ref=graph_ref,
                data=data,
                discipline=discipline,
                candidates=review_candidates,
                model=model,
            )
            link["matched_candidate_id"] = str(review_result.get("matched_candidate_id") or "").strip() or None
            link["confidence"] = str(review_result.get("confidence") or "").strip() or link.get("confidence")
            link["rationale"] = str(review_result.get("rationale") or "").strip() or link.get("rationale")
            link["reviewed_candidate_ids"] = [
                str(candidate_id).strip()
                for candidate_id in review_result.get("reviewed_candidate_ids") or []
                if str(candidate_id).strip()
            ]
            link["needs_visual_disambiguation"] = False
            link["review_stage"] = "visual_review"
            if review_raw.strip():
                visual_review_logs.append(f"## {graph_ref_id}\n{review_raw.strip()}")

        matched_candidate_ids = {
            str(row.get("matched_candidate_id") or "").strip()
            for row in raw_reference_links
            if isinstance(row, dict) and str(row.get("matched_candidate_id") or "").strip()
        }
        matched_candidates = [
            dict(candidate)
            for candidate in prepared_candidates
            if str(candidate.get("candidate_id") or "").strip() in matched_candidate_ids
        ]
        resolved_references = assign_reference_ids(matched_candidates)
        for resolved in resolved_references:
            media_path = stitch_reference_candidate(
                resolved,
                output_dir=reference_media_dir,
            )
            resolved["media_path"] = media_path or None
    return raw_reference_links, batch_link_raw, visual_review_logs, resolved_references


def extract_selected_reference_contexts_raw(
    *,
    article_id: str,
    discipline: str,
    body_text: str,
    references: list[dict[str, Any]],
    model: str | None = None,
    temperature: float = 0.0,
) -> tuple[list[dict[str, Any]], str]:
    llm = build_llm(model or TEXT_MODEL, temperature)
    context_system = get_graph_prompt_bundle(resolve_discipline(discipline))["REFERENCE_CONTEXT_SYSTEM"]
    inv = format_reference_inventory(references, discipline=discipline)
    user = build_reference_context_user_prompt(
        article_id=article_id,
        body_text=body_text,
        reference_inventory_lines=inv,
        discipline=discipline,
    )
    messages = [
        SystemMessage(content=context_system),
        HumanMessage(content=user),
    ]
    try:
        structured = invoke_structured_llm(
            llm,
            REFERENCE_CONTEXT_CARD_JSON_SCHEMA,
            messages,
            agent="scimmr.construction.reference_context_structured",
            method="json_schema",
            strict=True,
        )
        parsed = structured.get("parsed")
        if isinstance(parsed, dict) and isinstance(parsed.get("cards"), list):
            raw = str(structured.get("raw_text") or json.dumps(parsed, ensure_ascii=False, indent=2))
            return [item for item in parsed.get("cards") or [] if isinstance(item, dict)], raw
        logger.warning("reference context structured output returned no parsed cards; falling back")
    except Exception as e:
        logger.warning(
            "reference context structured output failed; falling back to text JSON parse: %s",
            e,
        )

    reply = invoke_llm(llm, messages, agent="scimmr.construction.reference_context")
    raw = message_text(reply)
    data = extract_json_object(raw)
    cards = data.get("cards") if isinstance(data, dict) else []
    return [item for item in cards or [] if isinstance(item, dict)], str(raw)


def _merge_selected_reference_contexts(
    selected_references: list[dict[str, Any]],
    llm_cards: list[dict[str, Any]],
    body_text: str,
) -> list[dict[str, Any]]:
    fallback_cards = build_reference_context_cards(selected_references, body_text)
    fallback_by_id = {
        str(card.get("reference_id") or "").strip(): card
        for card in fallback_cards
        if isinstance(card, dict) and str(card.get("reference_id") or "").strip()
    }
    llm_by_id = {
        str(card.get("reference_id") or "").strip(): card
        for card in llm_cards
        if isinstance(card, dict) and str(card.get("reference_id") or "").strip()
    }
    merged: list[dict[str, Any]] = []
    for row in selected_references:
        reference_id = str(row.get("reference_id") or "").strip()
        fallback = fallback_by_id.get(reference_id, {})
        llm_card = llm_by_id.get(reference_id, {})
        fallback_intro = str(fallback.get("introduction") or "").strip()
        llm_intro = str(llm_card.get("introduction") or "").strip()
        introduction = _merge_reference_introduction(llm_intro=llm_intro, fallback_intro=fallback_intro)
        merged.append(
            {
                **dict(row),
                "reference_id": reference_id,
                "paper_label": str(row.get("citation_hint") or row.get("paper_label") or "").strip() or None,
                "introduction": introduction or None,
            }
        )
    return merged


def _merge_reference_introduction(*, llm_intro: str, fallback_intro: str) -> str:
    llm_clean = str(sanitize_reference_introduction(llm_intro) or "").strip()
    fallback_clean = str(sanitize_reference_introduction(fallback_intro) or "").strip()
    if not llm_clean:
        return fallback_clean
    if not fallback_clean:
        return llm_clean
    if llm_clean == fallback_clean:
        return llm_clean
    if fallback_clean.lower() in llm_clean.lower():
        return llm_clean
    if llm_clean.lower() in fallback_clean.lower():
        return fallback_clean
    return f"{fallback_clean} {llm_clean}"

def _run_argument_extract_impl(
    *,
    article_id: str,
    discipline: str,
    content_list_json: Path,
    out_dir: Path,
    model: str | None = None,
    max_chars: int | None = 120_000,
    minimality_audit_llm: bool = False,
    minimality_audit_max_body_chars: int = 24_000,
    stage1_prefer_structured: bool = True,
    debug_artifacts: bool = False,
) -> Path:
    """
    Write ``argument_graph.json`` under ``out_dir``.

    若 ``minimality_audit_llm`` 为 True，在写入主 JSON 后额外调用一次 LLM，
    将逐边必要性意见写入 ``argument_graph.minimality_audit.json``，并在 ``meta.minimality_audit`` 中写入摘要统计。
    若 ``debug_artifacts`` 为 True，则额外写出一个 ``extract_debug.json``，收纳 stage-1 输入、
    各轮 LLM 原始输出与 linking/context 中间结果。
    """
    resolved_discipline = resolve_discipline(discipline)
    prompt_profile = resolve_prompt_profile(resolved_discipline)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = build_context_bundle(
        content_list_json,
        max_chars=max_chars,
    )
    body = bundle["body_text"]
    candidate_rows = [row for row in bundle.get("reference_candidates") or [] if isinstance(row, dict)]
    candidate_warnings = [row for row in bundle.get("candidate_warnings") or [] if isinstance(row, dict)]
    truncated = bool(bundle.get("truncated"))
    if truncated:
        logger.warning(
            "Article body truncated to max_chars=%s for argument extract",
            max_chars,
        )

    reference_media_dir = out_dir / "reference_media"
    selected_reference_context_raw = ""
    batch_link_raw = ""
    visual_review_logs: list[str] = []
    visual_evidence_rewrite_logs: list[str] = []
    visual_evidence_rewrite_stats: dict[str, Any] = {}
    raw_reference_links: list[dict[str, Any]] = []
    resolved_references: list[dict[str, Any]] = []

    data: dict[str, Any] = {}
    raw = ""
    feedback_text = ""
    for attempt_idx in range(_MAX_REFERENCE_REBUILD_ATTEMPTS + 1):
        data, raw = extract_argument_graph_raw(
            article_id=article_id,
            discipline=resolved_discipline,
            body_text=body,
            references=candidate_rows if feedback_text else [],
            model=model,
            prefer_structured=stage1_prefer_structured,
            feedback_text=feedback_text,
        )
        data = {
            **data,
            "nodes": _ensure_node_defaults(
                [node for node in data.get("nodes") or [] if isinstance(node, dict)]
            ),
        }
        raw_reference_links, batch_link_raw, visual_review_logs, resolved_references = _resolve_graph_references(
            data=data,
            discipline=resolved_discipline,
            candidate_rows=candidate_rows,
            reference_media_dir=reference_media_dir,
            model=model,
        )
        unresolved_ref_ids = [
            str(link.get("graph_ref_id") or "").strip()
            for link in raw_reference_links
            if isinstance(link, dict) and not str(link.get("matched_candidate_id") or "").strip()
        ]
        qualification_failures = _graph_qualification_failures(data)
        if not unresolved_ref_ids and not qualification_failures:
            break
        if attempt_idx >= _MAX_REFERENCE_REBUILD_ATTEMPTS:
            raise RuntimeError(
                "argument graph extraction failed qualification: "
                f"after {_MAX_REFERENCE_REBUILD_ATTEMPTS + 1} attempts; "
                f"unresolved_ref_ids={unresolved_ref_ids}; "
                f"qualification_failures={qualification_failures}"
            )
        feedback_text = _build_reference_rebuild_feedback(
            data=data,
            graph_ref_links=raw_reference_links,
            candidate_rows=candidate_rows,
            body_text=body,
            qualification_failures=qualification_failures,
        )
        logger.warning(
            "argument extract regenerate attempt=%d because graph failed qualification | unresolved_refs=%d | failures=%s",
            attempt_idx + 2,
            len(unresolved_ref_ids),
            "; ".join(qualification_failures) if qualification_failures else "(unresolved refs only)",
        )

    data = _apply_reference_resolution(
        data,
        resolved_rows=resolved_references,
        graph_ref_links=raw_reference_links,
        base_dir=out_dir,
    )
    data, visual_evidence_rewrite_logs, visual_evidence_rewrite_stats = _rewrite_evidence_with_visual_references(
        data,
        discipline=resolved_discipline,
        model=model,
        base_dir=out_dir,
    )
    data, prune_meta = prune_unclaimed_evidence_nodes(data)
    doc = normalize_argument_graph(
        data,
        article_id=article_id,
        discipline=resolved_discipline,
        prompt_profile=prompt_profile,
        content_list_path=_serialize_path_for_output(
            str(content_list_json.resolve()),
            base_dir=out_dir,
        )
        or str(content_list_json.resolve()),
        text_truncated=truncated,
        body_char_count=len(body),
        reference_inventory_count=len(resolved_references),
        max_chars_applied=max_chars,
    )
    if prune_meta:
        doc.setdefault("meta", {}).update(prune_meta)
    doc.setdefault("meta", {})["visual_evidence_rewrite"] = visual_evidence_rewrite_stats

    selected_reference_ids = _selected_reference_ids_from_doc(doc)
    selected_reference_context_cards: list[dict[str, Any]] = []

    doc = _prune_null_node_fields(doc)
    dest = out_dir / "argument_graph.json"
    dest.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    _cleanup_legacy_extract_artifacts(out_dir)
    if False and debug_artifacts:
        _write_extract_debug_artifacts(
            out_dir,
            article_id=article_id,
            content_list_json=content_list_json,
            body_text=body,
            argument_graph_raw=raw,
            batch_link_raw=batch_link_raw,
            visual_review_logs=visual_review_logs,
            raw_reference_links=raw_reference_links,
            candidate_warnings=candidate_warnings,
            selected_reference_context_raw=selected_reference_context_raw,
            selected_reference_context_cards=selected_reference_context_cards,
            visual_evidence_rewrite_logs=visual_evidence_rewrite_logs,
            visual_evidence_rewrite_stats=visual_evidence_rewrite_stats,
        )
    else:
        debug_path = out_dir / "extract_debug.json"
        if debug_path.is_file():
            debug_path.unlink()

    if False and minimality_audit_llm:
        from scimmr.construction.core.graph.minimality import (
            run_minimality_audit_llm,
            summarize_minimality_audit,
        )

        audit = run_minimality_audit_llm(
            doc,
            body,
            model=model,
            temperature=0.1,
            max_body_chars=minimality_audit_max_body_chars,
        )
        stats = summarize_minimality_audit(audit)
        audit_path = out_dir / "argument_graph.minimality_audit.json"
        audit_path.write_text(
            json.dumps(
                {"audit": audit, "stats": stats},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        doc.setdefault("meta", {})["minimality_audit"] = {
            "file": audit_path.name,
            **stats,
        }
        doc = _prune_null_node_fields(doc)
        dest.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("wrote minimality audit | %s", audit_path)

    meta = doc.get("meta") or {}
    miss = int(meta.get("evidence_missing_proven_by") or 0)
    if miss > 0:
        logger.warning(
            "%d evidence node(s) have no `proven_by` edge to figure_ref/table_ref/established_basis",
            miss,
        )
    miss_ref = int(meta.get("evidence_missing_ref_proven_by") or 0)
    if miss_ref > 0:
        logger.warning(
            "%d evidence node(s) do not have exactly one figure_ref/table_ref proof anchor",
            miss_ref,
        )
    multi_ref = int(meta.get("evidence_multiple_ref_proven_by") or 0)
    if multi_ref > 0:
        logger.warning(
            "%d evidence node(s) point to multiple figure_ref/table_ref anchors and violate ref-atomic evidence rules",
            multi_ref,
        )
    bad = int(meta.get("evidence_proven_by_non_figure_non_table_non_established") or 0)
    if bad > 0:
        logger.warning(
            "%d evidence node(s) have proven_by targets that are not figure_ref/table_ref/established_basis",
            bad,
        )
    orphan_b = int(meta.get("established_basis_without_incoming_support") or 0)
    if orphan_b > 0:
        logger.warning(
            "%d established_basis node(s) are disconnected from both evidence.proven_by and claim.supported_by",
            orphan_b,
        )
    bad_sb = int(meta.get("invalid_supported_by_edges") or 0)
    if bad_sb > 0:
        logger.warning(
            "%d supported_by edge(s) were dropped because they were not claim -> evidence|claim|established_basis",
            bad_sb,
        )
    bad_pb = int(meta.get("invalid_proven_by_edges") or 0)
    if bad_pb > 0:
        logger.warning(
            "%d proven_by edge(s) were dropped because they were not evidence -> figure_ref/table_ref/established_basis",
            bad_pb,
        )
    bad_other = int(meta.get("invalid_other_edges") or 0)
    if bad_other > 0:
        logger.warning(
            "%d edge(s) with unsupported type or missing endpoints were dropped during normalization",
            bad_other,
        )
    logger.info("wrote %s", dest)
    return dest


def run_argument_extract(
    *,
    article_id: str,
    discipline: str,
    content_list_json: Path,
    out_dir: Path,
    model: str | None = None,
    max_chars: int | None = 120_000,
    minimality_audit_llm: bool = False,
    minimality_audit_max_body_chars: int = 24_000,
    stage1_prefer_structured: bool = True,
    debug_artifacts: bool = False,
) -> Path:
    """Write ``argument_graph.json`` and include provider-reported LLM token usage."""
    with collect_llm_token_usage() as llm_token_calls:
        dest = _run_argument_extract_impl(
            article_id=article_id,
            discipline=discipline,
            content_list_json=content_list_json,
            out_dir=out_dir,
            model=model,
            max_chars=max_chars,
            minimality_audit_llm=minimality_audit_llm,
            minimality_audit_max_body_chars=minimality_audit_max_body_chars,
            stage1_prefer_structured=stage1_prefer_structured,
            debug_artifacts=debug_artifacts,
        )

    doc = json.loads(dest.read_text(encoding="utf-8"))
    doc["llm_token_usage"] = summarize_llm_token_usage(llm_token_calls)
    dest.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return dest
