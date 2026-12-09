"""Subgraph selection and witness-construction helpers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any

from scimmr.construction.core.qa.graph_utils import edges_list, node_by_id
from scimmr.construction.subgraph_closure import ARGUMENT_EDGE_TYPES, build_support_indexes


def load_argument_graph(path: Path | str) -> dict[str, Any]:
    p = Path(path).expanduser().resolve()
    return json.loads(p.read_text(encoding="utf-8"))


def _reference_nodes(nodes: list[Any]) -> list[dict[str, Any]]:
    return [
        n
        for n in nodes
        if isinstance(n, dict)
        and str(n.get("type", "") or "").lower() in {"figure_ref", "table_ref"}
    ]


def compute_proven_conjunction(figure_table_ids: list[str], doc: dict[str, Any]) -> set[str]:
    """
    合取语义前向不动点：
    - 初始激活：选中的 figure_ref/table_ref，以及图中全部 established_basis。
    - evidence：仅当其全部 proven_by 目标均已激活时激活。
    - claim：仅当其全部 supported_by 目标均已激活时激活。
    """
    nodes = doc.get("nodes") or []
    edges = edges_list(doc.get("edges"))
    nb = node_by_id(nodes)
    claim_supports, proven_targets, _, _ = build_support_indexes(edges, nb)

    proven: set[str] = set()
    for fid in figure_table_ids:
        if fid in nb:
            proven.add(fid)
    for nid, n in nb.items():
        if str(n.get("type", "") or "").lower() == "established_basis":
            proven.add(nid)

    changed = True
    while changed:
        changed = False
        for nid, n in nb.items():
            if nid in proven:
                continue
            nt = str(n.get("type", "") or "").lower()
            if nt == "evidence":
                targets = proven_targets.get(nid, [])
                if targets and all(t in proven for t in targets):
                    proven.add(nid)
                    changed = True
            elif nt == "claim":
                sups = claim_supports.get(nid, [])
                if sups and all(s in proven for s in sups):
                    proven.add(nid)
                    changed = True
    return proven


def backward_witness_for_claim(
    claim_id: str,
    proven: set[str],
    doc: dict[str, Any],
) -> set[str]:
    """
    从 claim 沿支撑关系向后收集见证集合：
    - claim -> supported_by 目标
    - evidence -> proven_by 目标
    """
    nb = node_by_id(doc.get("nodes") or [])
    if claim_id not in proven:
        return set()
    if str(nb.get(claim_id, {}).get("type", "") or "").lower() != "claim":
        return set()
    edges = edges_list(doc.get("edges"))
    claim_supports, proven_targets, _, _ = build_support_indexes(edges, nb)
    need: set[str] = set()
    stack = [claim_id]
    while stack:
        x = stack.pop()
        if x not in proven or x in need:
            continue
        need.add(x)
        nt = str(nb.get(x, {}).get("type", "") or "").lower()
        if nt == "claim":
            for s in claim_supports.get(x, []):
                if s in proven and s not in need:
                    stack.append(s)
        elif nt == "evidence":
            for p in proven_targets.get(x, []):
                if p in proven and p not in need:
                    stack.append(p)
    return need


def structure_score_in_nodes(doc: dict[str, Any], node_ids: set[str]) -> tuple[int, int, int]:
    nb = node_by_id(doc.get("nodes") or [])
    edges = edges_list(doc.get("edges"))
    cc = ec = 0
    for e in edges:
        if str(e.get("type", "") or "").lower() != "supported_by":
            continue
        s, t = str(e.get("source", "")), str(e.get("target", ""))
        if s not in node_ids or t not in node_ids:
            continue
        if str(nb.get(s, {}).get("type", "") or "").lower() != "claim":
            continue
        st = str(nb.get(t, {}).get("type", "") or "").lower()
        if st == "claim":
            cc += 1
        elif st == "evidence":
            ec += 1
    basis = sum(
        1
        for i in node_ids
        if str(nb.get(i, {}).get("type", "") or "").lower() == "established_basis"
    )
    return cc, ec, basis


def witness_score_key(doc: dict[str, Any], node_ids: set[str]) -> tuple[int, int, int, int]:
    cc, ec, basis = structure_score_in_nodes(doc, node_ids)
    return (cc + ec, cc, basis, len(node_ids))


@dataclass(frozen=True)
class ClaimWitnessCandidate:
    claim_id: str
    witness_node_ids: frozenset[str]
    reference_ids: tuple[str, ...]
    reference_count: int
    dependency_depth: int
    node_count: int
    witness_score: tuple[int, int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "focal_claim_id": self.claim_id,
            "witness_node_ids": sorted(self.witness_node_ids),
            "reference_ids": list(self.reference_ids),
            "reference_count": self.reference_count,
            "dependency_depth": self.dependency_depth,
            "node_count": self.node_count,
            "witness_score_key": list(self.witness_score),
        }


def claim_witness(doc: dict[str, Any], claim_id: str) -> set[str]:
    return backward_witness_for_claim(claim_id, set(node_by_id(doc.get("nodes") or [])), doc)


def reference_ids_in_nodes(doc: dict[str, Any], node_ids: set[str]) -> list[str]:
    return [str(n["id"]) for n in _reference_nodes(doc.get("nodes") or []) if str(n["id"]) in node_ids]


def _max_dependency_depth_within_scope(
    doc: dict[str, Any],
    root_node_id: str,
    scope: set[str],
) -> int:
    nb = node_by_id(doc.get("nodes") or [])
    edges = edges_list(doc.get("edges"))
    claim_supports, proven_targets, _, _ = build_support_indexes(edges, nb)
    memo: dict[str, int] = {}

    def visit(node_id: str) -> int:
        if node_id in memo:
            return memo[node_id]
        node_type = str(nb.get(node_id, {}).get("type", "") or "").lower()
        if node_type == "claim":
            deps = [dep for dep in claim_supports.get(node_id, []) if dep in scope]
        elif node_type == "evidence":
            deps = [dep for dep in proven_targets.get(node_id, []) if dep in scope]
        else:
            deps = []
        if not deps:
            memo[node_id] = 1
            return 1
        memo[node_id] = 1 + max(visit(dep) for dep in deps)
        return memo[node_id]

    return visit(root_node_id)


def best_focal_claim_and_witness(
    doc: dict[str, Any],
    proven: set[str],
) -> tuple[str | None, set[str]]:
    nb = node_by_id(doc.get("nodes") or [])
    candidates = [
        nid
        for nid in proven
        if str(nb.get(nid, {}).get("type", "") or "").lower() == "claim"
    ]
    top_candidates: list[tuple[str, set[str], int]] = []
    best_depth = -1
    for c in candidates:
        w = backward_witness_for_claim(c, proven, doc)
        if not w:
            continue
        depth = _max_dependency_depth_within_scope(doc, c, w)
        if depth > best_depth:
            best_depth = depth
            top_candidates = [(c, w, depth)]
        elif depth == best_depth:
            top_candidates.append((c, w, depth))
    if not top_candidates:
        return None, set()
    claim_id, witness, _ = random.choice(top_candidates)
    return claim_id, witness


def best_claim_witness_under_ref_constraints(
    doc: dict[str, Any],
    *,
    ref_count_min: int,
    ref_count_max: int,
) -> tuple[str | None, set[str], list[str]]:
    nb = node_by_id(doc.get("nodes") or [])
    candidates: list[tuple[str, set[str], list[str]]] = []
    for nid, node in nb.items():
        if str(node.get("type", "") or "").lower() != "claim":
            continue
        witness = claim_witness(doc, nid)
        if not witness:
            continue
        refs = reference_ids_in_nodes(doc, witness)
        ref_n = len(refs)
        if not (ref_count_min <= ref_n <= ref_count_max):
            continue
        candidates.append((nid, witness, refs))
    if not candidates:
        return None, set(), []
    claim_id, witness, refs = random.choice(candidates)
    return claim_id, witness, refs


def enumerate_claim_witness_candidates(
    doc: dict[str, Any],
    *,
    ref_count_min: int,
    ref_count_max: int,
) -> list[ClaimWitnessCandidate]:
    nb = node_by_id(doc.get("nodes") or [])
    by_witness: dict[frozenset[str], ClaimWitnessCandidate] = {}
    by_refs: dict[tuple[str, ...], ClaimWitnessCandidate] = {}
    for nid, node in nb.items():
        if str(node.get("type", "") or "").lower() != "claim":
            continue
        witness = claim_witness(doc, nid)
        if not witness:
            continue
        refs = tuple(reference_ids_in_nodes(doc, witness))
        ref_n = len(refs)
        if not (ref_count_min <= ref_n <= ref_count_max):
            continue
        frozen_witness = frozenset(witness)
        candidate = ClaimWitnessCandidate(
            claim_id=nid,
            witness_node_ids=frozen_witness,
            reference_ids=refs,
            reference_count=ref_n,
            dependency_depth=_max_dependency_depth_within_scope(doc, nid, witness),
            node_count=len(witness),
            witness_score=witness_score_key(doc, witness),
        )
        existing = by_witness.get(frozen_witness)
        if existing is not None and _candidate_quality_key(existing) >= _candidate_quality_key(candidate):
            continue
        by_witness[frozen_witness] = candidate

    for candidate in by_witness.values():
        existing = by_refs.get(candidate.reference_ids)
        if existing is None or _candidate_quality_key(candidate) > _candidate_quality_key(existing):
            by_refs[candidate.reference_ids] = candidate

    return sorted(by_refs.values(), key=_candidate_quality_key, reverse=True)


def _candidate_quality_key(candidate: ClaimWitnessCandidate) -> tuple[int, tuple[int, int, int, int], int, int, str]:
    return (
        candidate.dependency_depth,
        candidate.witness_score,
        candidate.reference_count,
        candidate.node_count,
        candidate.claim_id,
    )


def _jaccard_overlap(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set and not right_set:
        return 1.0
    union = left_set | right_set
    if not union:
        return 0.0
    return len(left_set & right_set) / len(union)


def select_diverse_claim_witness_candidates(
    doc: dict[str, Any],
    *,
    ref_count_min: int,
    ref_count_max: int,
    max_candidates: int = 4,
) -> list[ClaimWitnessCandidate]:
    candidates = enumerate_claim_witness_candidates(
        doc,
        ref_count_min=ref_count_min,
        ref_count_max=ref_count_max,
    )
    if max_candidates <= 0 or not candidates:
        return []
    if len(candidates) <= max_candidates:
        return list(candidates)

    sorted_c = sorted(candidates, key=_candidate_quality_key, reverse=True)
    selected: list[ClaimWitnessCandidate] = [sorted_c[0]]
    remaining = sorted_c[1:]

    max_d = max(c.dependency_depth for c in sorted_c)
    min_d = min(c.dependency_depth for c in sorted_c)
    max_r = max(c.reference_count for c in sorted_c)
    min_r = min(c.reference_count for c in sorted_c)
    dr = max(1, max_d - min_d)
    rr = max(1, max_r - min_r)

    def _norm(c: ClaimWitnessCandidate) -> tuple[float, float]:
        return ((c.dependency_depth - min_d) / dr, (c.reference_count - min_r) / rr)

    while remaining and len(selected) < max_candidates:
        sn = [_norm(s) for s in selected]

        def _key(c: ClaimWitnessCandidate) -> tuple[float, float]:
            cn = _norm(c)
            md = min(
                ((cn[0] - n[0]) ** 2 + (cn[1] - n[1]) ** 2) ** 0.5 for n in sn
            )
            ov = max(
                _jaccard_overlap(c.reference_ids, s.reference_ids) for s in selected
            )
            return (md, -ov)

        best = max(remaining, key=_key)
        selected.append(best)
        remaining = [c for c in remaining if c.claim_id != best.claim_id]

    return selected


def subgraph_from_node_set(
    doc: dict[str, Any],
    node_ids: set[str],
    figure_ids: list[str],
    *,
    derivation_mode: str,
    focal_claim_id: str | None = None,
    full_proven_size: int | None = None,
) -> dict[str, Any]:
    nodes = doc.get("nodes") or []
    edges = edges_list(doc.get("edges"))
    nb = node_by_id(nodes)
    sub_nodes = [nb[i] for i in node_ids if i in nb]
    sub_edges = [
        e
        for e in edges
        if str(e.get("source", "")) in node_ids
        and str(e.get("target", "")) in node_ids
        and str(e.get("type", "") or "").strip().lower() in ARGUMENT_EDGE_TYPES
    ]
    ref_ct = sum(
        1
        for n in sub_nodes
        if str(n.get("type", "") or "").lower() in {"figure_ref", "table_ref"}
    )
    basis_ct = sum(
        1 for n in sub_nodes if str(n.get("type", "") or "").lower() == "established_basis"
    )
    meta: dict[str, Any] = {
        "figure_ids": list(figure_ids),
        "node_count": len(sub_nodes),
        "edge_count": len(sub_edges),
        "derivation_mode": derivation_mode,
        "figure_table_ref_count": ref_ct,
        "established_basis_count": basis_ct,
    }
    if focal_claim_id:
        meta["focal_claim_id"] = focal_claim_id
    if full_proven_size is not None:
        meta["full_conjunction_proven_count"] = int(full_proven_size)
    return {
        "schema": doc.get("schema"),
        "article_id": doc.get("article_id"),
        "article_summary": doc.get("article_summary"),
        "subgraph_meta": meta,
        "nodes": sub_nodes,
        "edges": sub_edges,
    }


def subgraph_from_proven(
    doc: dict[str, Any],
    proven: set[str],
    figure_ids: list[str],
) -> dict[str, Any]:
    return subgraph_from_node_set(
        doc,
        proven,
        figure_ids,
        derivation_mode="full_support_conjunction",
        focal_claim_id=None,
        full_proven_size=len(proven),
    )


__all__ = [
    "backward_witness_for_claim",
    "best_claim_witness_under_ref_constraints",
    "best_focal_claim_and_witness",
    "ClaimWitnessCandidate",
    "claim_witness",
    "compute_proven_conjunction",
    "enumerate_claim_witness_candidates",
    "load_argument_graph",
    "reference_ids_in_nodes",
    "select_diverse_claim_witness_candidates",
    "structure_score_in_nodes",
    "subgraph_from_node_set",
    "subgraph_from_proven",
    "witness_score_key",
]
