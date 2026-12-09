"""Normalize multihop QA outputs into EvaluationSample for the MVP evaluation pipeline."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from scimmr.inference.core.qa_loader import _read_json, _select_payload, load_task_view

from .evaluation_schemas import EvaluationSample, QueryProfile
from .query_profile import build_query_profile


def _extract_witness_node_ids(payload: dict[str, Any]) -> list[str]:
    """Extract witness_node_ids following the plan's priority rules."""
    gold = payload.get("gold_derivation") or {}
    if not isinstance(gold, dict):
        gold = {}

    # Priority 1: direct witness_node_ids field
    witness = gold.get("witness_node_ids")
    if isinstance(witness, list) and witness:
        return [str(n) for n in witness]

    # Priority 2: from preferred_claim_trajectory.witness_node_ids
    traj = gold.get("preferred_claim_trajectory") or {}
    if isinstance(traj, dict):
        witness = traj.get("witness_node_ids")
        if isinstance(witness, list) and witness:
            return [str(n) for n in witness]

    # Fallback: collect from execution plan steps
    plan = gold.get("preferred_claim_execution_plan") or {}
    if isinstance(plan, dict):
        steps = plan.get("steps") or []
        node_ids: list[str] = []
        seen: set[str] = set()
        for step in steps:
            if not isinstance(step, dict):
                continue
            nid = str(step.get("derived_node_id") or "").strip()
            if nid and nid not in seen:
                node_ids.append(nid)
                seen.add(nid)
            for src in step.get("source_node_ids") or []:
                sid = str(src).strip()
                if sid and sid not in seen:
                    node_ids.append(sid)
                    seen.add(sid)
        if node_ids:
            return node_ids

    return []


def _extract_required_evidence_nodes(payload: dict[str, Any], subgraph: dict[str, Any]) -> list[str]:
    """Extract required evidence nodes: filter witness nodes by type==evidence, or fall back to execution plan evidence steps."""
    witness_ids = set(_extract_witness_node_ids(payload))

    # From subgraph: filter witness nodes of type evidence
    nodes = subgraph.get("nodes") or []
    evidence_from_witness: list[str] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        nid = str(node.get("id") or "").strip()
        ntype = str(node.get("type") or "").strip().lower()
        if nid in witness_ids and ntype == "evidence":
            evidence_from_witness.append(nid)

    if evidence_from_witness:
        return evidence_from_witness

    # Fallback: from execution plan observation/evidence steps
    gold = payload.get("gold_derivation") or {}
    if isinstance(gold, dict):
        plan = gold.get("preferred_claim_execution_plan") or {}
        if isinstance(plan, dict):
            steps = plan.get("steps") or []
            evidence_fallback: list[str] = []
            for step in steps:
                if not isinstance(step, dict):
                    continue
                if str(step.get("step_kind") or "").strip() in {"observation"}:
                    nid = str(step.get("derived_node_id") or "").strip()
                    if nid:
                        evidence_fallback.append(nid)
            if evidence_fallback:
                return evidence_fallback

    return []


def _extract_required_intermediate_claims(payload: dict[str, Any]) -> list[dict[str, str]]:
    """Extract required intermediate claims from execution plan."""
    gold = payload.get("gold_derivation") or {}
    if not isinstance(gold, dict):
        return []

    plan = gold.get("preferred_claim_execution_plan") or {}
    if not isinstance(plan, dict):
        return []

    claims: list[dict[str, str]] = []
    for step in plan.get("steps") or []:
        if not isinstance(step, dict):
            continue
        if str(step.get("step_kind") or "").strip() == "intermediate_claim":
            claims.append({
                "node_id": str(step.get("derived_node_id") or "").strip(),
                "statement": str(step.get("derived_statement") or "").strip(),
            })
    return claims


def _extract_required_basis_nodes(payload: dict[str, Any], subgraph: dict[str, Any]) -> list[str]:
    """Extract required basis nodes: established_basis nodes in subgraph associated with witness/dependency."""
    witness_ids = set(_extract_witness_node_ids(payload))

    nodes = subgraph.get("nodes") or []
    basis: list[str] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        nid = str(node.get("id") or "").strip()
        ntype = str(node.get("type") or "").strip().lower()
        if ntype == "established_basis" and nid in witness_ids:
            basis.append(nid)

    return basis


def _extract_missing_knowledge_units(payload: dict[str, Any]) -> list[str]:
    """Extract missing knowledge units from transition bridges."""
    planner = payload.get("llm_question_planner") or {}
    if not isinstance(planner, dict):
        return []

    bridges = planner.get("transition_bridges") or []
    units: list[str] = []
    for bridge in bridges:
        if not isinstance(bridge, dict):
            continue
        for unit in bridge.get("missing_knowledge_units") or []:
            text = str(unit).strip()
            if text:
                units.append(text)
    return units


def _extract_final_claim(payload: dict[str, Any]) -> dict[str, str]:
    """Extract final claim from execution plan."""
    gold = payload.get("gold_derivation") or {}
    if not isinstance(gold, dict):
        return {"node_id": "", "statement": ""}

    plan = gold.get("preferred_claim_execution_plan") or {}
    if not isinstance(plan, dict):
        return {"node_id": "", "statement": ""}

    for step in plan.get("steps") or []:
        if not isinstance(step, dict):
            continue
        if str(step.get("step_kind") or "").strip() == "final_claim":
            return {
                "node_id": str(step.get("derived_node_id") or "").strip(),
                "statement": str(step.get("derived_statement") or "").strip(),
            }

    # Fallback: use preferred_claim_id from plan
    claim_id = str(plan.get("preferred_claim_id") or "").strip()
    claim_label = str(plan.get("preferred_claim_label") or "").strip()
    return {"node_id": claim_id, "statement": claim_label}


def _extract_dependency_path(payload: dict[str, Any]) -> list[str]:
    """Extract dependency path from execution plan steps in order."""
    gold = payload.get("gold_derivation") or {}
    if not isinstance(gold, dict):
        return []

    plan = gold.get("preferred_claim_execution_plan") or {}
    if not isinstance(plan, dict):
        return []

    path: list[str] = []
    for step in plan.get("steps") or []:
        if not isinstance(step, dict):
            continue
        nid = str(step.get("derived_node_id") or "").strip()
        if nid:
            path.append(nid)
    return path


def _compute_dependency_depth_from_payload(
    payload: dict[str, Any],
    witness_node_ids: list[str],
) -> int:
    """Compute the witness-scoped longest dependency-chain depth from the root claim.

    Depth definition matches the QA generation side:
    - start at the root/final claim
    - claim nodes depend on source_node_ids
    - evidence nodes depend on source_node_ids that stay inside witness scope
    - each hop adds 1
    - leaf depth is 1
    """
    gold = payload.get("gold_derivation") or {}
    if not isinstance(gold, dict):
        return 0

    trajectory = gold.get("preferred_claim_trajectory") or {}
    if isinstance(trajectory, dict):
        raw_depth = trajectory.get("dependency_depth")
        if isinstance(raw_depth, int) and raw_depth > 0:
            return raw_depth

    candidate_selection = payload.get("candidate_selection") or {}
    if isinstance(candidate_selection, dict):
        raw_depth = candidate_selection.get("dependency_depth")
        if isinstance(raw_depth, int) and raw_depth > 0:
            return raw_depth

    subgraph = payload.get("subgraph") or {}
    if isinstance(subgraph, dict):
        subgraph_meta = subgraph.get("subgraph_meta") or {}
        if isinstance(subgraph_meta, dict):
            raw_depth = subgraph_meta.get("dependency_depth")
            if isinstance(raw_depth, int) and raw_depth > 0:
                return raw_depth
            nested_selection = subgraph_meta.get("candidate_selection") or {}
            if isinstance(nested_selection, dict):
                raw_depth = nested_selection.get("dependency_depth")
                if isinstance(raw_depth, int) and raw_depth > 0:
                    return raw_depth

    plan = gold.get("preferred_claim_execution_plan") or {}
    if not isinstance(plan, dict):
        return 0

    steps = plan.get("steps") or []
    if not isinstance(steps, list) or not steps:
        return 0

    scope = set(witness_node_ids)
    by_node_id: dict[str, dict[str, Any]] = {}
    for step in steps:
        if not isinstance(step, dict):
            continue
        node_id = str(step.get("derived_node_id") or "").strip()
        if node_id:
            by_node_id[node_id] = step

    final_claim = _extract_final_claim(payload)
    root_node_id = str(final_claim.get("node_id") or "").strip()
    if not root_node_id and steps:
        last_step = steps[-1]
        if isinstance(last_step, dict):
            root_node_id = str(last_step.get("derived_node_id") or "").strip()
    if not root_node_id:
        return 0

    memo: dict[str, int] = {}
    visiting: set[str] = set()

    def visit(node_id: str) -> int:
        if node_id in memo:
            return memo[node_id]
        if node_id in visiting:
            return 1
        step = by_node_id.get(node_id)
        if not isinstance(step, dict):
            memo[node_id] = 1
            return 1
        visiting.add(node_id)
        deps = [
            str(dep).strip()
            for dep in step.get("source_node_ids") or []
            if str(dep).strip() and str(dep).strip() in scope and str(dep).strip() in by_node_id
        ]
        if not deps:
            depth = 1
        else:
            depth = 1 + max(visit(dep) for dep in deps)
        visiting.remove(node_id)
        memo[node_id] = depth
        return depth

    return visit(root_node_id)


def _extract_standard_answer(payload: dict[str, Any]) -> str:
    """Extract standard answer with llm_standard_answer.answer as the primary source."""
    llm_standard_answer = payload.get("llm_standard_answer") or {}
    if isinstance(llm_standard_answer, dict):
        answer = str(llm_standard_answer.get("answer") or "").strip()
        if answer:
            return answer

    gold = payload.get("gold_derivation") or {}
    if isinstance(gold, dict):
        answer = str(gold.get("standard_answer") or gold.get("gold_answer") or "").strip()
        if answer:
            return answer

    final_claim = _extract_final_claim(payload)
    return final_claim.get("statement", "")


_QA_LOCAL_REF_PATTERN = re.compile(r"^(image|table)_\d+$")


def _validate_qa_local_reference_ids(payload: dict[str, Any]) -> list[str]:
    """Check that all reference IDs follow QA-local contract (image_N / table_N).

    Returns a list of invalid IDs found. Empty list means all IDs are valid.
    """
    invalid: list[str] = []

    def _check(ids: list[Any]) -> None:
        for rid in ids:
            sid = str(rid).strip()
            if sid and not _QA_LOCAL_REF_PATTERN.match(sid):
                invalid.append(sid)

    # selected_reference_ids
    _check(payload.get("selected_reference_ids") or [])

    # candidate_selection.reference_ids
    cs = payload.get("candidate_selection") or {}
    if isinstance(cs, dict):
        _check(cs.get("reference_ids") or [])

    # subgraph.subgraph_meta.figure_ids
    subgraph = payload.get("subgraph") or {}
    if isinstance(subgraph, dict):
        meta = subgraph.get("subgraph_meta") or {}
        if isinstance(meta, dict):
            _check(meta.get("figure_ids") or [])

    # gold_derivation.preferred_claim_execution_plan.steps[*].source_reference_ids
    gold = payload.get("gold_derivation") or {}
    if isinstance(gold, dict):
        plan = gold.get("preferred_claim_execution_plan") or {}
        if isinstance(plan, dict):
            for step in plan.get("steps") or []:
                if isinstance(step, dict):
                    _check(step.get("source_reference_ids") or [])

    return invalid


def normalize_sample(
    payload: dict[str, Any],
    *,
    article_id: str = "",
    candidate_id: str = "",
    sample_id: str = "",
    qa_json_path: str = "",
) -> tuple[EvaluationSample, list[str]]:
    """Normalize a QA payload into an EvaluationSample.

    Returns (sample, review_flags) where review_flags documents any fallbacks applied.
    """
    review_flags: list[str] = []

    # QA-local reference contract check: reject old ref_* format
    invalid_ref_ids = _validate_qa_local_reference_ids(payload)
    if invalid_ref_ids:
        review_flags.append("invalid_qa_reference_contract")

    subgraph = payload.get("subgraph") or {}
    if not isinstance(subgraph, dict):
        subgraph = {}

    selected_reference_ids = [str(r) for r in payload.get("selected_reference_ids") or []]
    required_reference_ids = list(selected_reference_ids)

    witness_node_ids = _extract_witness_node_ids(payload)
    if not witness_node_ids:
        review_flags.append("empty_witness_node_ids")

    required_evidence_nodes = _extract_required_evidence_nodes(payload, subgraph)
    required_intermediate_claims = _extract_required_intermediate_claims(payload)
    required_basis_nodes = _extract_required_basis_nodes(payload, subgraph)
    missing_knowledge_units = _extract_missing_knowledge_units(payload)
    final_claim = _extract_final_claim(payload)
    dependency_path = _extract_dependency_path(payload)
    dependency_depth = _compute_dependency_depth_from_payload(payload, witness_node_ids)
    standard_answer = _extract_standard_answer(payload)

    if not standard_answer:
        review_flags.append("empty_standard_answer")

    # Question extraction
    llm_question = payload.get("llm_question")
    question = ""
    if isinstance(llm_question, dict):
        question = str(llm_question.get("question") or "").strip()

    # Build query profile
    query_profile = build_query_profile(
        required_reference_ids=required_reference_ids,
        required_evidence_nodes=required_evidence_nodes,
        required_intermediate_claims=required_intermediate_claims,
        required_basis_nodes=required_basis_nodes,
        missing_knowledge_units=missing_knowledge_units,
        final_claim_statement=final_claim.get("statement", ""),
        question=question,
        dependency_path=dependency_path,
        dependency_depths={0: dependency_depth} if dependency_depth > 0 else None,
    )

    sample = EvaluationSample(
        sample_id=sample_id,
        article_id=article_id,
        candidate_id=candidate_id,
        question=question,
        selected_reference_ids=selected_reference_ids,
        witness_node_ids=witness_node_ids,
        required_reference_ids=required_reference_ids,
        required_evidence_nodes=required_evidence_nodes,
        required_intermediate_claims=required_intermediate_claims,
        required_basis_nodes=required_basis_nodes,
        missing_knowledge_units=missing_knowledge_units,
        final_claim=final_claim,
        dependency_path=dependency_path,
        standard_answer=standard_answer,
        subgraph=subgraph,
        query_profile=query_profile,
    )
    return sample, review_flags


def load_samples_from_qa_json(
    qa_json_path: str | Path,
    *,
    candidate_id: str | None = None,
) -> list[tuple[EvaluationSample, list[str]]]:
    """Load and normalize all candidates from a multihop_qa_output.json into EvaluationSamples.

    Each item is (sample, review_flags).
    """
    path = Path(qa_json_path).expanduser().resolve()
    data = _read_json(path)
    article_id = str(data.get("article_id") or "").strip()

    candidates = data.get("question_candidates")
    if isinstance(candidates, list) and candidates:
        results: list[tuple[EvaluationSample, list[str]]] = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            cid = str(candidate.get("candidate_id") or "").strip()
            if candidate_id and cid != candidate_id:
                continue
            sid = f"{article_id}:{cid}" if article_id else cid
            sample, flags = normalize_sample(
                candidate,
                article_id=article_id,
                candidate_id=cid,
                sample_id=sid,
                qa_json_path=str(path),
            )
            results.append((sample, flags))
        return results

    # Root-level payload
    cid = str(data.get("candidate_id") or "root").strip() or "root"
    sid = f"{article_id}:{cid}" if article_id else cid
    sample, flags = normalize_sample(
        data,
        article_id=article_id,
        candidate_id=cid,
        sample_id=sid,
        qa_json_path=str(path),
    )
    return [(sample, flags)]


__all__ = ["load_samples_from_qa_json", "normalize_sample"]
