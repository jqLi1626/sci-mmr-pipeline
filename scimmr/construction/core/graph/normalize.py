"""Argument-graph normalization and edge-semantic validation."""

from __future__ import annotations

from typing import Any

_PROOF_NODE_TYPES = frozenset({"figure_ref", "table_ref", "established_basis"})
_REF_NODE_TYPES = frozenset({"figure_ref", "table_ref"})
# 论证图只保留 supported_by / proven_by；松散「关联」边不参与推理与可视化语义。
_DISALLOWED_EDGE_TYPES = frozenset({"related_to", "related", "related_edge"})


def _hoist_nested_proven_by_from_nodes(nodes: list[Any]) -> tuple[list[Any], list[dict[str, Any]]]:
    """LLMs sometimes embed ``proven_by`` on evidence nodes; vis/validators only read top-level ``edges``."""
    cleaned: list[Any] = []
    hoisted: list[dict[str, Any]] = []
    for node in nodes:
        if not isinstance(node, dict):
            cleaned.append(node)
            continue
        node_id = str(node.get("id") or "")
        node_type = str(node.get("type") or "").lower()
        if node_type == "evidence" and "proven_by" in node:
            proven_by = node.get("proven_by")
            if isinstance(proven_by, list):
                for item in proven_by:
                    if isinstance(item, dict):
                        target = str(item.get("target") or "")
                        edge_type = str(item.get("type") or "proven_by").lower()
                        if not target or edge_type != "proven_by":
                            continue
                        edge: dict[str, Any] = {
                            "source": node_id,
                            "target": target,
                            "type": "proven_by",
                        }
                        confidence = item.get("confidence")
                        if confidence is not None:
                            edge["confidence"] = confidence
                        rationale = item.get("rationale")
                        if rationale is not None and str(rationale).strip():
                            edge["rationale"] = str(rationale).strip()
                        hoisted.append(edge)
                    elif isinstance(item, str) and item.strip():
                        hoisted.append(
                            {
                                "source": node_id,
                                "target": item.strip(),
                                "type": "proven_by",
                            }
                        )
            node = {key: value for key, value in node.items() if key != "proven_by"}
        cleaned.append(node)
    return cleaned, hoisted


def _merge_edges_dedup(
    existing: list[Any],
    extra: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str]] = set()
    merged: list[dict[str, Any]] = []
    for edge in list(existing) + extra:
        if not isinstance(edge, dict):
            continue
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        edge_type = str(edge.get("type") or "").lower()
        key = (source, target, edge_type)
        if key in seen:
            continue
        seen.add(key)
        merged.append(edge)
    return merged


def merge_argument_edges_dedup(
    existing: list[Any],
    extra: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return _merge_edges_dedup(existing, extra)


def _drop_loose_association_edges(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        edge
        for edge in edges
        if isinstance(edge, dict)
        and str(edge.get("type", "") or "").strip().lower() not in _DISALLOWED_EDGE_TYPES
    ]


def _flip_proven_by_if_reversed(
    edges: list[dict[str, Any]],
    node_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Canonical proven_by: source=evidence, target=figure_ref|table_ref|established_basis."""
    evidence_ids = {
        node_id
        for node_id, node in node_by_id.items()
        if str(node.get("type") or "").lower() == "evidence"
    }
    normalized: list[dict[str, Any]] = []
    for edge in edges:
        if str(edge.get("type") or "").lower() != "proven_by":
            normalized.append(edge)
            continue
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        source_type = str(node_by_id.get(source, {}).get("type") or "").lower()
        target_type = str(node_by_id.get(target, {}).get("type") or "").lower()
        if source in evidence_ids and target_type in _PROOF_NODE_TYPES:
            normalized.append(edge)
        elif target in evidence_ids and source_type in _PROOF_NODE_TYPES:
            flipped = dict(edge)
            flipped["source"], flipped["target"] = target, source
            normalized.append(flipped)
        else:
            normalized.append(edge)
    return normalized


def _partition_argument_edges(
    edges: list[dict[str, Any]],
    node_by_id: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Split edges into valid vs invalid according to argument-graph semantics."""
    kept: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    stats = {
        "invalid_supported_by_edges": 0,
        "invalid_proven_by_edges": 0,
        "invalid_other_edges": 0,
    }

    for idx, edge in enumerate(edges):
        if not isinstance(edge, dict):
            continue
        edge_type = str(edge.get("type", "") or "").strip().lower()
        source = str(edge.get("source", "") or "")
        target = str(edge.get("target", "") or "")
        if not source or not target or source not in node_by_id or target not in node_by_id:
            reason = "missing_endpoint_or_unknown_node"
            if edge_type == "supported_by":
                stats["invalid_supported_by_edges"] += 1
            elif edge_type == "proven_by":
                stats["invalid_proven_by_edges"] += 1
            else:
                stats["invalid_other_edges"] += 1
            invalid.append(
                {
                    "original_index": idx,
                    "edge": dict(edge),
                    "reason": reason,
                    "source_type": str(node_by_id.get(source, {}).get("type") or "").lower(),
                    "target_type": str(node_by_id.get(target, {}).get("type") or "").lower(),
                }
            )
            continue

        source_type = str(node_by_id[source].get("type", "") or "").lower()
        target_type = str(node_by_id[target].get("type", "") or "").lower()

        if edge_type == "supported_by":
            if source_type == "claim" and target_type in {"evidence", "claim", "established_basis"}:
                kept.append(edge)
            else:
                stats["invalid_supported_by_edges"] += 1
                invalid.append(
                    {
                        "original_index": idx,
                        "edge": dict(edge),
                        "reason": "supported_by_must_be_claim_to_evidence_claim_or_established_basis",
                        "source_type": source_type,
                        "target_type": target_type,
                    }
                )
        elif edge_type == "proven_by":
            if source_type == "evidence" and target_type in _PROOF_NODE_TYPES:
                kept.append(edge)
            else:
                stats["invalid_proven_by_edges"] += 1
                invalid.append(
                    {
                        "original_index": idx,
                        "edge": dict(edge),
                        "reason": "proven_by_must_be_evidence_to_proof_anchor",
                        "source_type": source_type,
                        "target_type": target_type,
                    }
                )
        else:
            stats["invalid_other_edges"] += 1
            invalid.append(
                {
                    "original_index": idx,
                    "edge": dict(edge),
                    "reason": "unsupported_edge_type",
                    "source_type": source_type,
                    "target_type": target_type,
                }
            )

    evidence_ref_edges: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    kept_final: list[dict[str, Any]] = []
    invalidated_edge_ids: set[int] = set()
    for edge in kept:
        if str(edge.get("type", "") or "").strip().lower() != "proven_by":
            continue
        source = str(edge.get("source", "") or "")
        target = str(edge.get("target", "") or "")
        target_type = str(node_by_id.get(target, {}).get("type", "") or "").lower()
        if source and target_type in _REF_NODE_TYPES:
            evidence_ref_edges.setdefault(source, []).append((id(edge), edge))

    for evidence_id, ref_edges in evidence_ref_edges.items():
        if len(ref_edges) <= 1:
            continue
        for _, edge in ref_edges:
            invalidated_edge_ids.add(id(edge))
            stats["invalid_proven_by_edges"] += 1
            invalid.append(
                {
                    "original_index": next(
                        (
                            idx
                            for idx, candidate in enumerate(edges)
                            if candidate is edge
                        ),
                        -1,
                    ),
                    "edge": dict(edge),
                    "reason": "evidence_must_have_exactly_one_ref_proof_anchor",
                    "source_type": "evidence",
                    "target_type": str(node_by_id.get(str(edge.get("target", "") or ""), {}).get("type") or "").lower(),
                }
            )

    for edge in kept:
        if id(edge) not in invalidated_edge_ids:
            kept_final.append(edge)

    return kept_final, invalid, stats


def partition_argument_edges(
    edges: list[dict[str, Any]],
    node_by_id: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    return _partition_argument_edges(edges, node_by_id)


def _filter_invalid_argument_edges(
    edges: list[dict[str, Any]],
    node_by_id: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    kept, _, stats = _partition_argument_edges(edges, node_by_id)
    return kept, stats


def clean_argument_graph_components(
    nodes: list[Any],
    edges: list[Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    raw_nodes = nodes if isinstance(nodes, list) else []
    raw_edges = edges if isinstance(edges, list) else []
    cleaned_nodes, hoisted_proven_by = _hoist_nested_proven_by_from_nodes(raw_nodes)
    node_rows = [node for node in cleaned_nodes if isinstance(node, dict)]
    edge_rows = merge_argument_edges_dedup(raw_edges, hoisted_proven_by)
    node_by_id = {
        str(node["id"]): node
        for node in node_rows
        if node.get("id")
    }
    edge_rows = _flip_proven_by_if_reversed(edge_rows, node_by_id)
    edge_rows = _drop_loose_association_edges(edge_rows)
    return node_rows, edge_rows, node_by_id


def prune_unclaimed_evidence_nodes(
    data: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    nodes, edges, node_by_id = clean_argument_graph_components(
        data.get("nodes"),
        data.get("edges"),
    )
    claim_ids = {
        node_id
        for node_id, node in node_by_id.items()
        if str(node.get("type", "") or "").lower() == "claim"
    }
    evidence_ids = {
        node_id
        for node_id, node in node_by_id.items()
        if str(node.get("type", "") or "").lower() == "evidence"
    }
    claimed_evidence_ids = {
        str(edge.get("target", "") or "")
        for edge in edges
        if (
            isinstance(edge, dict)
            and str(edge.get("type", "") or "").lower() == "supported_by"
            and str(edge.get("source", "") or "") in claim_ids
            and str(edge.get("target", "") or "") in evidence_ids
        )
    }
    pruned_evidence_ids = sorted(evidence_ids - claimed_evidence_ids)
    if not pruned_evidence_ids:
        return dict(data), {"pruned_unclaimed_evidence_nodes": 0, "pruned_unclaimed_evidence_ids": []}

    pruned_id_set = set(pruned_evidence_ids)
    kept_nodes = [
        node
        for node in nodes
        if str(node.get("id", "") or "") not in pruned_id_set
    ]
    kept_edges = [
        edge
        for edge in edges
        if str(edge.get("source", "") or "") not in pruned_id_set
        and str(edge.get("target", "") or "") not in pruned_id_set
    ]
    out = dict(data)
    out["nodes"] = kept_nodes
    out["edges"] = kept_edges
    return out, {
        "pruned_unclaimed_evidence_nodes": len(pruned_evidence_ids),
        "pruned_unclaimed_evidence_ids": pruned_evidence_ids,
    }


def normalize_argument_graph(
    data: dict[str, Any],
    *,
    article_id: str,
    discipline: str | None = None,
    prompt_profile: str | None = None,
    content_list_path: str,
    text_truncated: bool,
    body_char_count: int,
    reference_inventory_count: int,
    max_chars_applied: int | None,
) -> dict[str, Any]:
    nodes, edges, node_by_id_pre = clean_argument_graph_components(
        data.get("nodes"),
        data.get("edges"),
    )
    raw_edges = list(edges)
    raw_ref_counts: dict[str, int] = {}
    for edge in raw_edges:
        if not isinstance(edge, dict):
            continue
        if str(edge.get("type", "") or "").lower() != "proven_by":
            continue
        source = str(edge.get("source", "") or "")
        target = str(edge.get("target", "") or "")
        if (
            source in node_by_id_pre
            and str(node_by_id_pre.get(source, {}).get("type", "") or "").lower() == "evidence"
            and str(node_by_id_pre.get(target, {}).get("type", "") or "").lower() in _REF_NODE_TYPES
        ):
            raw_ref_counts[source] = raw_ref_counts.get(source, 0) + 1
    edges, invalid_edge_stats = _filter_invalid_argument_edges(edges, node_by_id_pre)
    figure_count = sum(
        1
        for node in nodes
        if isinstance(node, dict) and str(node.get("type", "") or "").lower() == "figure_ref"
    )
    table_count = sum(
        1
        for node in nodes
        if isinstance(node, dict) and str(node.get("type", "") or "").lower() == "table_ref"
    )
    basis_count = sum(
        1
        for node in nodes
        if isinstance(node, dict) and str(node.get("type", "") or "").lower() == "established_basis"
    )
    evidence_ids = {
        str(node["id"])
        for node in nodes
        if isinstance(node, dict) and node.get("id") and str(node.get("type", "") or "").lower() == "evidence"
    }
    node_by_id = {
        str(node["id"]): node
        for node in nodes
        if isinstance(node, dict) and node.get("id")
    }
    proven_from_evidence: dict[str, list[str]] = {evidence_id: [] for evidence_id in evidence_ids}
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        if str(edge.get("type", "") or "").lower() != "proven_by":
            continue
        source = str(edge.get("source", ""))
        target = str(edge.get("target", ""))
        if source in evidence_ids:
            proven_from_evidence[source].append(target)
    evidence_count = len(evidence_ids)
    evidence_missing_proof = sum(1 for evidence_id in evidence_ids if not proven_from_evidence.get(evidence_id))
    evidence_missing_ref = 0
    evidence_multiple_refs = sum(1 for count in raw_ref_counts.values() if count > 1)
    evidence_bad_proof = 0
    ref_evidence_fanout: dict[str, int] = {}
    for evidence_id, targets in proven_from_evidence.items():
        if not targets:
            evidence_missing_ref += 1
            continue
        target_types = [
            str(node_by_id.get(target_id, {}).get("type", "") or "").lower()
            for target_id in targets
            if target_id in node_by_id
        ]
        if any(target_type not in _PROOF_NODE_TYPES for target_type in target_types):
            evidence_bad_proof += 1
        ref_targets = [
            target_id
            for target_id in targets
            if str(node_by_id.get(target_id, {}).get("type", "") or "").lower() in _REF_NODE_TYPES
        ]
        if not ref_targets:
            evidence_missing_ref += 1
        for ref_target in ref_targets:
            ref_evidence_fanout[ref_target] = ref_evidence_fanout.get(ref_target, 0) + 1

    basis_ids = {
        str(node["id"])
        for node in nodes
        if isinstance(node, dict) and node.get("id") and str(node.get("type", "") or "").lower() == "established_basis"
    }
    proven_by_targets = {
        str(edge.get("target", ""))
        for edge in edges
        if isinstance(edge, dict) and str(edge.get("type", "") or "").lower() == "proven_by"
    }
    supported_by_targets = {
        str(edge.get("target", ""))
        for edge in edges
        if isinstance(edge, dict) and str(edge.get("type", "") or "").lower() == "supported_by"
    }
    basis_support_targets = proven_by_targets | supported_by_targets
    orphan_basis_count = sum(1 for basis_id in basis_ids if basis_id not in basis_support_targets)
    refs_with_multiple_evidence = sum(1 for count in ref_evidence_fanout.values() if count > 1)
    max_evidence_per_ref = max(ref_evidence_fanout.values(), default=0)

    return {
        "schema": "argument_kg_v2",
        "article_id": article_id,
        "discipline": str(discipline or "").strip() or None,
        "prompt_profile": str(prompt_profile or "").strip() or None,
        "content_list_path": content_list_path,
        "article_summary": str(data.get("article_summary", "") or "").strip(),
        "text_truncated": bool(text_truncated),
        "meta": {
            "body_char_count": int(body_char_count),
            "reference_inventory_count": int(reference_inventory_count),
            "evidence_nodes": evidence_count,
            "evidence_missing_proven_by": evidence_missing_proof,
            "evidence_missing_ref_proven_by": evidence_missing_ref,
            "evidence_multiple_ref_proven_by": evidence_multiple_refs,
            "evidence_proven_by_non_figure_non_table_non_established": evidence_bad_proof,
            "figure_ref_nodes": figure_count,
            "table_ref_nodes": table_count,
            "proof_ref_nodes": figure_count + table_count,
            "established_basis_nodes": basis_count,
            "established_basis_without_incoming_support": orphan_basis_count,
            "ref_nodes_with_multiple_evidence": refs_with_multiple_evidence,
            "max_evidence_per_ref": max_evidence_per_ref,
            **invalid_edge_stats,
            "max_chars_applied": max_chars_applied,
        },
        "nodes": nodes,
        "edges": edges,
    }


__all__ = [
    "clean_argument_graph_components",
    "merge_argument_edges_dedup",
    "_drop_loose_association_edges",
    "_filter_invalid_argument_edges",
    "_flip_proven_by_if_reversed",
    "_hoist_nested_proven_by_from_nodes",
    "_merge_edges_dedup",
    "_partition_argument_edges",
    "normalize_argument_graph",
    "partition_argument_edges",
    "prune_unclaimed_evidence_nodes",
]
