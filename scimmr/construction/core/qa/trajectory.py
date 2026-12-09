"""Trajectory and gold-derivation helpers for QA generation."""

from __future__ import annotations

from typing import Any

from scimmr.construction.core.qa.graph_utils import edges_list, node_by_id
from scimmr.construction.subgraph_closure import build_support_indexes


def _node_label(node: dict[str, Any], *, max_len: int = 400) -> str:
    attrs = node.get("attributes") or {}
    if str(node.get("type") or "").strip().lower() == "evidence":
        visual = str(node.get("visual_evidence_text") or "").strip()
        if visual:
            return visual[:max_len]
    raw = node.get("label") or node.get("caption_text") or (attrs.get("citation") if isinstance(attrs, dict) else "") or ""
    return str(raw or "")[:max_len]


def _preferred_claim_label(gold_derivation: dict[str, Any]) -> str:
    trajectory = gold_derivation.get("preferred_claim_trajectory") or {}
    if isinstance(trajectory, dict):
        label = str(trajectory.get("preferred_claim_label") or "").strip()
        if label:
            return label
    focal = str(gold_derivation.get("focal_claim_id") or "").strip()
    for claim in gold_derivation.get("claims_detail", []):
        if isinstance(claim, dict) and str(claim.get("claim_id") or "") == focal:
            return str(claim.get("label") or "").strip()
    return ""


def _minimum_intermediate_conclusions_from_steps(steps: list[dict[str, Any]]) -> int:
    intermediate_claims = [
        step
        for step in steps[:-1]
        if isinstance(step, dict) and str(step.get("derived_node_type") or "").lower() == "claim"
    ]
    if not intermediate_claims:
        return 1
    return max(1, min(3, len(intermediate_claims)))


def _required_intermediate_node_ids_from_steps(steps: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for step in steps[:-1]:
        if not isinstance(step, dict):
            continue
        if str(step.get("derived_node_type") or "").lower() != "claim":
            continue
        node_id = str(step.get("derived_node_id") or "").strip()
        if node_id:
            out.append(node_id)
    return out


def _dependency_pairs_from_steps(
    steps: list[dict[str, Any]],
    node_types: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    type_map = node_types or {}
    derived_node_ids = {
        str(step.get("derived_node_id") or "").strip()
        for step in steps
        if isinstance(step, dict)
    }
    pairs: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for step in steps:
        if not isinstance(step, dict):
            continue
        to_node = str(step.get("derived_node_id") or "").strip()
        if not to_node:
            continue
        for source in step.get("source_node_ids") or []:
            src = str(source or "").strip()
            if not src or src not in derived_node_ids:
                continue
            src_type = str(type_map.get(src, "") or "").lower()
            if src_type and src_type not in {"evidence", "claim"}:
                continue
            key = (src, to_node)
            if key in seen:
                continue
            seen.add(key)
            pairs.append({"from_node_id": src, "to_node_id": to_node})
    return pairs


def _default_response_requirements(steps: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "min_intermediate_conclusions": _minimum_intermediate_conclusions_from_steps(steps),
        "require_evidence_attribution": True,
        "require_dependency_explanation": True,
        "forbid_direct_final_only": True,
    }


def build_preferred_claim_execution_plan(
    trajectory: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(trajectory, dict):
        return None
    steps = trajectory.get("steps")
    if not isinstance(steps, list) or not steps:
        return None
    step_map: dict[str, int] = {}
    for step in steps:
        if not isinstance(step, dict):
            continue
        node_id = str(step.get("derived_node_id") or "").strip()
        if node_id:
            step_map[node_id] = int(step.get("step") or len(step_map) + 1)

    plan_steps: list[dict[str, Any]] = []
    for idx, step in enumerate(steps, 1):
        if not isinstance(step, dict):
            continue
        node_type = str(step.get("derived_node_type") or "").lower()
        if idx == len(steps):
            step_kind = "final_claim"
        elif node_type == "evidence":
            step_kind = "observation"
        else:
            step_kind = "intermediate_claim"
        dependency_step_ids = sorted(
            {
                step_map[str(src or "").strip()]
                for src in step.get("source_node_ids") or []
                if str(src or "").strip() in step_map
            }
        )
        plan_steps.append(
            {
                "step": idx,
                "step_kind": step_kind,
                "derived_node_id": str(step.get("derived_node_id") or ""),
                "derived_node_type": node_type,
                "derived_statement": str(step.get("derived_statement") or ""),
                "source_node_ids": [str(x) for x in step.get("source_node_ids") or []],
                "source_reference_ids": [str(x) for x in step.get("source_reference_ids") or []],
                "source_basis_ids": [str(x) for x in step.get("source_basis_ids") or []],
                "dependency_step_ids": dependency_step_ids,
                "requires_all_inputs": True,
            }
        )
    return {
        "preferred_claim_id": str(trajectory.get("preferred_claim_id") or ""),
        "preferred_claim_label": str(trajectory.get("preferred_claim_label") or ""),
        "steps": plan_steps,
    }


def _count_figure_table_refs_in_proven(proven: set[str], nb: dict[str, dict[str, Any]]) -> int:
    return sum(
        1
        for i in proven
        if str(nb.get(i, {}).get("type", "") or "").lower() in {"figure_ref", "table_ref"}
    )


def build_preferred_claim_trajectory(
    doc: dict[str, Any],
    proven: set[str],
    *,
    witness: set[str] | None,
    focal_claim_id: str | None,
) -> dict[str, Any] | None:
    if not focal_claim_id:
        return None
    nb = node_by_id(doc.get("nodes") or [])
    if focal_claim_id not in nb or focal_claim_id not in proven:
        return None

    edges = edges_list(doc.get("edges"))
    claim_supports, proven_targets, _, _ = build_support_indexes(edges, nb)

    def dependency_ids(node_id: str) -> list[str]:
        node_type = str(nb.get(node_id, {}).get("type", "") or "").lower()
        if node_type == "claim":
            raw = claim_supports.get(node_id, [])
        elif node_type == "evidence":
            raw = proven_targets.get(node_id, [])
        else:
            raw = []
        return [dep for dep in raw if dep in scope and dep in proven]

    def backward_witness(node_id: str) -> set[str]:
        need: set[str] = set()
        stack = [node_id]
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

    scope = set(witness or ())
    if not scope:
        scope = backward_witness(focal_claim_id)
    if not scope:
        return None

    ordered_nodes: list[str] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node_id: str) -> None:
        if node_id in visited or node_id not in scope or node_id not in proven:
            return
        if node_id in visiting:
            return
        visiting.add(node_id)
        for dep in dependency_ids(node_id):
            visit(dep)
        visiting.remove(node_id)
        visited.add(node_id)
        ordered_nodes.append(node_id)

    visit(focal_claim_id)

    steps: list[dict[str, Any]] = []
    basis_ids: set[str] = set()
    for node_id in ordered_nodes:
        node = nb.get(node_id)
        if not node:
            continue
        node_type = str(node.get("type", "") or "").lower()
        if node_type not in {"evidence", "claim"}:
            continue
        deps = dependency_ids(node_id)
        if not deps:
            continue
        source_reference_ids = [
            dep
            for dep in deps
            if str(nb.get(dep, {}).get("type", "") or "").lower() in {"figure_ref", "table_ref"}
        ]
        source_basis_ids = [
            dep
            for dep in deps
            if str(nb.get(dep, {}).get("type", "") or "").lower() == "established_basis"
        ]
        basis_ids.update(source_basis_ids)
        steps.append(
            {
                "step": len(steps) + 1,
                "derived_node_id": node_id,
                "derived_node_type": node_type,
                "derived_statement": _node_label(node),
                "source_node_ids": list(deps),
                "source_reference_ids": source_reference_ids,
                "source_basis_ids": source_basis_ids,
            }
        )

    if not steps or steps[-1]["derived_node_id"] != focal_claim_id:
        return None

    allowed_reference_ids = [
        nid
        for nid, node in nb.items()
        if nid in scope and str(node.get("type", "") or "").lower() in {"figure_ref", "table_ref"}
    ]
    return {
        "preferred_claim_id": focal_claim_id,
        "preferred_claim_label": _node_label(nb[focal_claim_id]),
        "witness_node_ids": sorted(scope),
        "allowed_reference_ids": allowed_reference_ids,
        "allowed_basis_ids": sorted(basis_ids),
        "steps": steps,
    }


def build_gold_derivation(
    doc: dict[str, Any],
    figure_ids: list[str],
    proven: set[str],
    *,
    witness: set[str] | None = None,
    focal_claim_id: str | None = None,
) -> dict[str, Any]:
    nb = node_by_id(doc.get("nodes") or [])
    edges = edges_list(doc.get("edges"))
    claim_supports, _, evidences_for_proof, _ = build_support_indexes(edges, nb)

    claim_filter = witness if witness is not None else None

    claim_ids_sorted: list[str] = []
    for nid in sorted(proven):
        if str(nb.get(nid, {}).get("type", "") or "").lower() != "claim":
            continue
        if claim_filter is not None and nid not in claim_filter:
            continue
        claim_ids_sorted.append(nid)
    if focal_claim_id and focal_claim_id in claim_ids_sorted:
        claim_ids_sorted = [focal_claim_id] + [c for c in claim_ids_sorted if c != focal_claim_id]

    claims_detail: list[dict[str, Any]] = []
    for nid in claim_ids_sorted:
        sups = claim_supports.get(nid, [])
        claims_detail.append(
            {
                "claim_id": nid,
                "label": str(nb[nid].get("label", "") or ""),
                "supporter_ids": list(sups),
                "supporters": [
                    {
                        "id": s,
                        "type": str(nb[s].get("type", "") or ""),
                        "label": str(nb[s].get("label", "") or "")[:400],
                    }
                    for s in sups
                    if s in nb
                ],
            }
        )

    ev_filter = witness if witness is not None else proven
    by_reference: list[dict[str, Any]] = []
    for fid in figure_ids:
        evs = [e for e in evidences_for_proof.get(fid, []) if e in ev_filter]
        row: dict[str, Any] = {
            "reference_id": fid,
            "caption_text": str(nb.get(fid, {}).get("caption_text") or ""),
            "grounded_evidence_ids": evs,
        }
        if not evs:
            row["note"] = "该引用下无能进入合取激活集合的论据（可能缺少其它证明锚或入边支撑不齐）"
        by_reference.append(row)

    out: dict[str, Any] = {
        "schema": "full_support_conjunction_v1",
        "proven_node_ids": sorted(proven),
        "qa_eligible_claim_ids": [c["claim_id"] for c in claims_detail],
        "claims_detail": claims_detail,
        "by_reference": by_reference,
    }
    if witness is not None:
        out["witness_node_ids"] = sorted(witness)
    if focal_claim_id:
        out["focal_claim_id"] = focal_claim_id
        trajectory = build_preferred_claim_trajectory(
            doc,
            proven,
            witness=witness,
            focal_claim_id=focal_claim_id,
        )
        if trajectory:
            out["preferred_claim_trajectory"] = trajectory
            execution_plan = build_preferred_claim_execution_plan(trajectory)
            if execution_plan:
                out["preferred_claim_execution_plan"] = execution_plan
    return out


__all__ = [
    "_count_figure_table_refs_in_proven",
    "_default_response_requirements",
    "_dependency_pairs_from_steps",
    "_minimum_intermediate_conclusions_from_steps",
    "_preferred_claim_label",
    "_required_intermediate_node_ids_from_steps",
    "build_gold_derivation",
    "build_preferred_claim_execution_plan",
    "build_preferred_claim_trajectory",
]
