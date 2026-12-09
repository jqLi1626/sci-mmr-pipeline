"""论证子图：沿 supported_by / proven_by 做支撑闭包与质量指标（无 LLM）。"""

from __future__ import annotations

from typing import Any

# 与 argument_prompts / normalize 一致。
ARGUMENT_EDGE_TYPES = frozenset({"supported_by", "proven_by"})
_PROOF_TYPES = frozenset({"figure_ref", "table_ref", "established_basis"})


def build_support_indexes(
    edges: list[dict[str, Any]],
    node_by_id: dict[str, dict[str, Any]],
) -> tuple[
    dict[str, list[str]],
    dict[str, list[str]],
    dict[str, list[str]],
    dict[str, list[str]],
]:
    """
    - claim_supports[c]: 所有 u 满足 claim c --supported_by--> u
    - proven_targets[e]: 所有 p 满足 e --proven_by--> p（e 为 evidence）
    - evidences_for_proof[p]: 所有 e 满足 e --proven_by--> p
    - claims_for_supporter[u]: 所有 c 满足 claim c --supported_by--> u
    """
    claim_supports: dict[str, list[str]] = {}
    proven_targets_raw: dict[str, list[str]] = {}
    evidences_for_proof: dict[str, list[str]] = {}
    claims_for_supporter: dict[str, list[str]] = {}

    for e in edges:
        if not isinstance(e, dict):
            continue
        et = str(e.get("type", "") or "").strip().lower()
        if et not in ARGUMENT_EDGE_TYPES:
            continue
        s, t = str(e.get("source", "")), str(e.get("target", ""))
        if not s or not t or s not in node_by_id or t not in node_by_id:
            continue
        st = str(node_by_id[s].get("type", "") or "").lower()
        tt = str(node_by_id[t].get("type", "") or "").lower()

        if et == "supported_by" and st == "claim" and tt in {"evidence", "claim", "established_basis"}:
            claim_supports.setdefault(s, []).append(t)
            claims_for_supporter.setdefault(t, []).append(s)
        elif et == "proven_by" and st == "evidence" and tt in _PROOF_TYPES:
            proven_targets_raw.setdefault(s, []).append(t)

    proven_targets: dict[str, list[str]] = {}
    for evidence_id, targets in proven_targets_raw.items():
        ref_targets = [
            target
            for target in targets
            if str(node_by_id.get(target, {}).get("type", "") or "").lower() in {"figure_ref", "table_ref"}
        ]
        if len(ref_targets) != 1:
            continue
        proven_targets[evidence_id] = list(targets)
        for target in targets:
            evidences_for_proof.setdefault(target, []).append(evidence_id)

    return claim_supports, proven_targets, evidences_for_proof, claims_for_supporter


def expand_support_closure(
    seed_ids: set[str],
    edges: list[dict[str, Any]],
    node_by_id: dict[str, dict[str, Any]],
) -> set[str]:
    """
    支撑闭包（合取语义）：

    - 选中 claim ⇒ 必须包含其**全部** outgoing supported_by 的 target；
    - 选中 evidence ⇒ 必须包含其**全部** proven_by 的 target（图/表/公认依据）；
    - 选中 figure_ref / table_ref / established_basis ⇒ 必须包含所有对该证明锚点发出 proven_by 的 evidence
      （避免「只有图节点、无论据」的悬空引用）。

    在有限图上迭代至不动点。
    """
    (
        claim_supports,
        proven_targets,
        evidences_for_proof,
        claims_for_supporter,
    ) = build_support_indexes(edges, node_by_id)
    keep: set[str] = {nid for nid in seed_ids if nid in node_by_id}
    while True:
        changed = False
        for nid in list(keep):
            nt = str(node_by_id[nid].get("type", "") or "").lower()

            if nt == "claim":
                for u in claim_supports.get(nid, []):
                    if u in node_by_id and u not in keep:
                        keep.add(u)
                        changed = True

            elif nt == "evidence":
                for p in proven_targets.get(nid, []):
                    if p in node_by_id and p not in keep:
                        keep.add(p)
                        changed = True
                for c in claims_for_supporter.get(nid, []):
                    if c in node_by_id and c not in keep:
                        keep.add(c)
                        changed = True

            elif nt in _PROOF_TYPES:
                for ev in evidences_for_proof.get(nid, []):
                    if ev in node_by_id and ev not in keep:
                        keep.add(ev)
                        changed = True
                if nt == "established_basis":
                    for c in claims_for_supporter.get(nid, []):
                        if c in node_by_id and c not in keep:
                            keep.add(c)
                            changed = True

        if not changed:
            break

    return keep


def count_figure_table_refs(
    node_ids: set[str],
    node_by_id: dict[str, dict[str, Any]],
) -> int:
    return sum(
        1
        for nid in node_ids
        if nid in node_by_id
        and str(node_by_id[nid].get("type", "") or "").lower() in {"figure_ref", "table_ref"}
    )


def count_established_basis(
    node_ids: set[str],
    node_by_id: dict[str, dict[str, Any]],
) -> int:
    return sum(
        1
        for nid in node_ids
        if nid in node_by_id
        and str(node_by_id[nid].get("type", "") or "").lower() == "established_basis"
    )


def build_incoming_support_src_types(
    edges: list[dict[str, Any]],
    node_by_id: dict[str, dict[str, Any]],
) -> dict[str, set[str]]:
    """claim_id -> {'evidence'|'claim'} 来源类型集合。"""
    incoming: dict[str, set[str]] = {}
    for e in edges:
        if not isinstance(e, dict):
            continue
        if str(e.get("type", "") or "").strip().lower() != "supported_by":
            continue
        s, t = str(e.get("source", "")), str(e.get("target", ""))
        if not s or not t:
            continue
        st = str(node_by_id.get(s, {}).get("type", "") or "").lower()
        tt = str(node_by_id.get(t, {}).get("type", "") or "").lower()
        if st == "claim" and tt in {"evidence", "claim", "established_basis"}:
            incoming.setdefault(s, set()).add(tt)
    return incoming


def subgraph_quality_metrics(
    keep: set[str],
    node_by_id: dict[str, dict[str, Any]],
    incoming_support_src_types: dict[str, set[str]],
) -> dict[str, Any]:
    """与多跳选题偏好对齐：混合支撑 claim 数、basis 数、节点规模。"""
    claims_in = [nid for nid in keep if str(node_by_id.get(nid, {}).get("type", "") or "").lower() == "claim"]
    mixed = sum(
        1
        for cid in claims_in
        if {"evidence", "claim"}.issubset(incoming_support_src_types.get(cid, set()))
    )
    basis_n = count_established_basis(keep, node_by_id)
    fig_tab_n = count_figure_table_refs(keep, node_by_id)
    # 主目标：混合支撑优先，其次 basis，略偏好更大连通论证链（路径信息量）
    score = mixed * 1000 + basis_n * 50 + len(keep)
    return {
        "mixed_support_claim_count": mixed,
        "established_basis_count": basis_n,
        "figure_table_ref_count": fig_tab_n,
        "node_count": len(keep),
        "subgraph_quality_score": score,
    }


def ref_constraint_ok(
    fig_tab_count: int,
    ref_min: int | None,
    ref_max: int | None,
) -> bool:
    if ref_min is not None and fig_tab_count < ref_min:
        return False
    if ref_max is not None and fig_tab_count > ref_max:
        return False
    return True
