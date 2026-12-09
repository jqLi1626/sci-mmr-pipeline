"""Small shared helpers for QA-oriented HTML visualizations."""

from __future__ import annotations

import json
import re
from typing import Any

from scimmr.construction.shared.reference_nodes import reference_display_text


def edges_for_vis(subgraph: dict[str, Any]) -> list[dict[str, str]]:
    edges = subgraph.get("edges")
    if not isinstance(edges, list):
        return []
    out: list[dict[str, str]] = []
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        source = str(edge.get("source") or "").strip()
        target = str(edge.get("target") or "").strip()
        if not source or not target:
            continue
        row: dict[str, str] = {
            "source": source,
            "target": target,
            "label": str(edge.get("type") or edge.get("label") or "").strip(),
        }
        rationale = str(edge.get("rationale") or "").strip()
        if not rationale and isinstance(edge.get("attributes"), dict):
            rationale = str((edge.get("attributes") or {}).get("rationale") or "").strip()
        if rationale:
            row["rationale"] = rationale
        out.append(row)
    return out


def node_lookup(subgraph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    nodes = subgraph.get("nodes")
    if not isinstance(nodes, list):
        return {}
    return {
        str(node.get("id") or "").strip(): node
        for node in nodes
        if isinstance(node, dict) and str(node.get("id") or "").strip()
    }


def node_kind_label(node_type: str) -> str:
    value = str(node_type or "").strip().lower()
    if value == "claim":
        return "Claim"
    if value == "evidence":
        return "Evidence"
    if value == "figure_ref":
        return "Figure"
    if value == "table_ref":
        return "Table"
    if value == "established_basis":
        return "Basis"
    return value or "Node"


def node_text(node_id: str, node_by_id: dict[str, dict[str, Any]]) -> str:
    node = node_by_id.get(node_id)
    if not isinstance(node, dict):
        return node_id
    return str(reference_display_text(node) or node.get("label") or node_id).strip()


def script_json(data: Any) -> str:
    text = json.dumps(data, ensure_ascii=False)
    return re.sub(r"</script", r"<\\/script", text, flags=re.IGNORECASE)


__all__ = [
    "edges_for_vis",
    "node_kind_label",
    "node_lookup",
    "node_text",
    "script_json",
]
