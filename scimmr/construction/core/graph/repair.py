"""LLM-assisted repair for invalid argument-graph edges."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from scimmr.construction.core.graph.normalize import merge_argument_edges_dedup, partition_argument_edges
from scimmr.construction.core.graph.prompts import build_argument_repair_user_prompt
from scimmr.construction.prompts.registry import get_graph_prompt_bundle, resolve_discipline
from scimmr.construction.schemas.argument_graph import ARGUMENT_REPAIR_JSON_SCHEMA
from scimmr.construction.shared.config import TEXT_MODEL
from scimmr.construction.shared.json_parse import extract_json_object
from scimmr.construction.shared.llm import build_llm, invoke_llm, invoke_structured_llm, message_text

logger = logging.getLogger(__name__)


def _truncate_text(text: str, max_chars: int) -> str:
    raw = str(text or "")
    if max_chars <= 0 or len(raw) <= max_chars:
        return raw
    keep = max(0, max_chars - 24)
    return raw[:keep] + "\n...[truncated]..."


def repair_invalid_argument_edges(
    *,
    article_id: str,
    discipline: str,
    body_text: str,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    invalid_edges: list[dict[str, Any]],
    model: str | None = None,
    temperature: float = 0.0,
    max_body_chars: int = 24_000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Ask the LLM to repair only the invalid subgraph; fallback remains downstream filtering."""
    llm = build_llm(model or TEXT_MODEL, temperature)
    resolved_discipline = resolve_discipline(discipline)
    repair_system = get_graph_prompt_bundle(resolved_discipline)["ARGUMENT_REPAIR_SYSTEM"]
    body_block = _truncate_text(body_text, max_body_chars)
    invalid_payload = [{"index": idx, **item} for idx, item in enumerate(invalid_edges)]
    base_messages = [
        SystemMessage(content=repair_system),
        HumanMessage(
            content=build_argument_repair_user_prompt(
                article_id=article_id,
                body_text=body_block,
                nodes=nodes,
                edges=edges,
                invalid_edges=invalid_payload,
                discipline=resolved_discipline,
            )
        ),
    ]
    last_data: dict[str, Any] | None = None
    existing_ids = {
        str(node.get("id"))
        for node in nodes
        if isinstance(node, dict) and str(node.get("id") or "").strip()
    }

    for attempt in range(1, 4):
        try:
            structured = invoke_structured_llm(
                llm,
                ARGUMENT_REPAIR_JSON_SCHEMA,
                base_messages,
                agent="scimmr.construction.argument_extract_repair_structured",
                method="json_schema",
                strict=True,
            )
            parsed = structured.get("parsed")
            if isinstance(parsed, dict):
                data = parsed
            else:
                logger.warning("argument repair structured output returned no parsed dict; falling back")
                reply = invoke_llm(llm, base_messages, agent="scimmr.construction.argument_extract_repair")
                data = extract_json_object(message_text(reply))
        except Exception as exc:
            logger.warning(
                "argument repair structured output failed; falling back to text JSON parse: %s",
                exc,
            )
            reply = invoke_llm(llm, base_messages, agent="scimmr.construction.argument_extract_repair")
            data = extract_json_object(message_text(reply))
        last_data = data

        nodes_to_add = data.get("nodes_to_add")
        edges_to_add = data.get("edges_to_add")
        to_remove = data.get("invalid_edge_indices_to_remove")
        if not isinstance(nodes_to_add, list):
            nodes_to_add = []
        if not isinstance(edges_to_add, list):
            edges_to_add = []
        if not isinstance(to_remove, list) or not all(isinstance(idx, int) for idx in to_remove):
            to_remove = []

        candidate_nodes = [node for node in nodes if isinstance(node, dict)] + [
            node for node in nodes_to_add if isinstance(node, dict)
        ]
        node_by_id = {
            str(node.get("id")): node
            for node in candidate_nodes
            if isinstance(node, dict) and str(node.get("id") or "").strip()
        }
        new_ids = [str(node.get("id") or "").strip() for node in nodes_to_add if isinstance(node, dict)]
        duplicate_new_ids = len(new_ids) != len({node_id for node_id in new_ids if node_id})
        existing_id_clashes = any(node_id in existing_ids for node_id in new_ids if node_id)
        bad_new_types = any(
            str(node.get("type", "") or "").lower() not in {"evidence", "claim"}
            for node in nodes_to_add
            if isinstance(node, dict)
        )
        remove_set = set(to_remove)
        bad_remove = any(idx < 0 or idx >= len(invalid_edges) for idx in remove_set)
        raw_remove_indices = {
            int(invalid_edges[idx]["original_index"])
            for idx in remove_set
            if not bad_remove
        }
        repaired_edges = [
            edge
            for idx, edge in enumerate(edges)
            if isinstance(edge, dict) and idx not in raw_remove_indices
        ] + [edge for edge in edges_to_add if isinstance(edge, dict)]
        _, residual_invalid, _ = partition_argument_edges(repaired_edges, node_by_id)

        if (
            not duplicate_new_ids
            and not existing_id_clashes
            and not bad_new_types
            and not bad_remove
            and not residual_invalid
        ):
            new_nodes = [node for node in nodes if isinstance(node, dict)] + [
                node for node in nodes_to_add if isinstance(node, dict)
            ]
            return new_nodes, merge_argument_edges_dedup(repaired_edges, []), {
                "attempts": attempt,
                "repaired_invalid_edges": len(remove_set),
                "added_nodes": len(nodes_to_add),
                "added_edges": len(edges_to_add),
                "used_llm_repair": True,
            }

        feedback_parts: list[str] = []
        if duplicate_new_ids:
            feedback_parts.append("nodes_to_add contains duplicate ids")
        if existing_id_clashes:
            feedback_parts.append("nodes_to_add reused an existing id")
        if bad_new_types:
            feedback_parts.append("nodes_to_add contains non-claim/non-evidence types")
        if bad_remove:
            feedback_parts.append("invalid_edge_indices_to_remove contains out-of-range indices")
        if residual_invalid:
            feedback_parts.append("the proposed repaired graph still contains invalid edges")
        base_messages = list(base_messages) + [
            HumanMessage(
                content=(
                    "你上一版修复未通过程序校验，原因："
                    + "；".join(feedback_parts)
                    + "。请只输出新的修复 JSON。"
                )
            )
        ]
        logger.warning(
            "argument repair regenerate attempt=%d reason=%s",
            attempt,
            "; ".join(feedback_parts),
        )

    logger.warning("argument repair failed after retries; falling back to filtering invalid edges")
    return [node for node in nodes if isinstance(node, dict)], [
        edge for edge in edges if isinstance(edge, dict)
    ], {
        "attempts": 3,
        "repaired_invalid_edges": 0,
        "added_nodes": 0,
        "added_edges": 0,
        "used_llm_repair": False,
        "repair_error": "repair_failed_validation",
        "last_response": last_data or {},
    }


__all__ = ["repair_invalid_argument_edges"]
