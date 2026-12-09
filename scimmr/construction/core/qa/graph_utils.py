"""Shared graph-shape helpers for QA subgraph and trajectory code."""

from __future__ import annotations

from typing import Any


def edges_list(edges: Any) -> list[dict[str, Any]]:
    if not isinstance(edges, list):
        return []
    return [edge for edge in edges if isinstance(edge, dict)]


def node_by_id(nodes: list[Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for node in nodes:
        if isinstance(node, dict) and node.get("id"):
            out[str(node["id"])] = node
    return out


__all__ = ["edges_list", "node_by_id"]
