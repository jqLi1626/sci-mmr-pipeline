"""Load multihop QA outputs into a normalized agent task view."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schemas import TaskStep, TaskView


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"qa json must contain an object root: {path}")
    return data


def _select_payload(data: dict[str, Any], *, candidate_id: str | None) -> tuple[dict[str, Any], str]:
    candidates = data.get("question_candidates")
    if isinstance(candidates, list) and candidates:
        chosen_id = str(candidate_id or "").strip()
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            current_id = str(candidate.get("candidate_id") or "").strip()
            if chosen_id and current_id == chosen_id:
                return candidate, current_id
        first = candidates[0]
        if isinstance(first, dict):
            return first, str(first.get("candidate_id") or "candidate_01").strip() or "candidate_01"
    if candidate_id and str(data.get("candidate_id") or "").strip() != candidate_id:
        raise ValueError(f"candidate_id {candidate_id!r} does not match qa json payload")
    fallback_id = str(data.get("candidate_id") or "root").strip() or "root"
    return data, fallback_id


def _question_text(payload: dict[str, Any]) -> str:
    llm_question = payload.get("llm_question")
    if isinstance(llm_question, dict):
        question = str(llm_question.get("question") or "").strip()
        if question:
            return question
    return ""


def _reference_nodes(subgraph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for node in subgraph.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        node_id = str(node.get("id") or "").strip()
        node_type = str(node.get("type") or "").strip().lower()
        if node_id and node_type in {"figure_ref", "table_ref"}:
            out[node_id] = node
    return out


def _execution_step_index(payload: dict[str, Any]) -> dict[int, dict[str, Any]]:
    plan = ((payload.get("gold_derivation") or {}).get("preferred_claim_execution_plan") or {}).get("steps") or []
    index: dict[int, dict[str, Any]] = {}
    for step in plan:
        if not isinstance(step, dict):
            continue
        try:
            step_id = int(step.get("step"))
        except (TypeError, ValueError):
            continue
        index[step_id] = step
    return index


def _task_step_from_execution(step: dict[str, Any]) -> TaskStep:
    return TaskStep(
        step_id=int(step.get("step")),
        step_kind=str(step.get("step_kind") or ""),
        derived_node_id=str(step.get("derived_node_id") or ""),
        derived_statement=str(step.get("derived_statement") or ""),
        source_reference_ids=[str(item) for item in step.get("source_reference_ids") or []],
        dependency_step_ids=[int(item) for item in step.get("dependency_step_ids") or []],
    )


def _evidence_steps(payload: dict[str, Any]) -> list[TaskStep]:
    planner = payload.get("llm_question_planner") or {}
    execution_index = _execution_step_index(payload)
    steps: list[TaskStep] = []
    for item in planner.get("evidence_dialogues") or []:
        if not isinstance(item, dict):
            continue
        try:
            step_id = int(item.get("step"))
        except (TypeError, ValueError):
            continue
        execution = execution_index.get(step_id, {})
        steps.append(
            TaskStep(
                step_id=step_id,
                step_kind="observation",
                derived_node_id=str(item.get("derived_node_id") or execution.get("derived_node_id") or ""),
                derived_statement=str(item.get("derived_statement") or execution.get("derived_statement") or ""),
                source_reference_ids=[str(item_id) for item_id in item.get("source_reference_ids") or execution.get("source_reference_ids") or []],
                dependency_step_ids=[int(dep) for dep in execution.get("dependency_step_ids") or []],
            )
        )
    return steps


def _claim_steps(payload: dict[str, Any]) -> tuple[list[TaskStep], TaskStep | None]:
    plan = ((payload.get("gold_derivation") or {}).get("preferred_claim_execution_plan") or {}).get("steps") or []
    claims: list[TaskStep] = []
    final_step: TaskStep | None = None
    for raw in plan:
        if not isinstance(raw, dict):
            continue
        step = _task_step_from_execution(raw)
        if step.step_kind == "intermediate_claim":
            claims.append(step)
        elif step.step_kind == "final_claim":
            final_step = step
    return claims, final_step


def load_task_view(qa_json_path: str | Path, *, candidate_id: str | None = None) -> TaskView:
    path = Path(qa_json_path).expanduser().resolve()
    data = _read_json(path)
    payload, resolved_candidate_id = _select_payload(data, candidate_id=candidate_id)
    subgraph = payload.get("subgraph") or {}
    if not isinstance(subgraph, dict) or not isinstance(subgraph.get("nodes"), list):
        raise ValueError(f"qa json does not contain a usable subgraph: {path}")
    evidence_steps = _evidence_steps(payload)
    claim_steps, final_step = _claim_steps(payload)
    article_id = str(payload.get("article_id") or data.get("article_id") or "").strip()
    discipline = str(payload.get("discipline") or data.get("discipline") or "").strip()
    prompt_profile = str(payload.get("prompt_profile") or data.get("prompt_profile") or "").strip()
    task_id = f"{article_id or path.stem}:{resolved_candidate_id}"
    return TaskView(
        task_id=task_id,
        source_path=str(path),
        base_dir=str(path.parent),
        article_id=article_id,
        discipline=discipline,
        prompt_profile=prompt_profile,
        candidate_id=resolved_candidate_id,
        question=_question_text(payload),
        question_prefix="",
        selected_reference_ids=[str(item) for item in payload.get("selected_reference_ids") or data.get("selected_reference_ids") or []],
        reference_nodes=_reference_nodes(subgraph),
        evidence_steps=evidence_steps,
        claim_steps=claim_steps,
        final_step=final_step,
        subgraph=subgraph,
    )


__all__ = ["load_task_view"]
