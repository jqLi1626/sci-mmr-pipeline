"""Evaluation runner: wires samples, batch outputs, graders, and aggregation."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from scimmr.inference.core.token_usage import (
    coerce_token_usage_summary,
    collect_token_usage,
    empty_token_usage_summary,
    merge_token_usage_summaries,
    summarize_token_usage,
)
from scimmr.inference.core.trajectory import load_trajectory

from .evaluation_loader import load_samples_from_qa_json
from .evaluation_schemas import (
    BucketSummary,
    CapabilityScores,
    EvaluationAggregateSummary,
    EvaluationResult,
    RuleDiagnostics,
)
from .graders import (
    _compute_use_of_references,
    build_communication_judge_input,
    build_correctness_judge_input,
    build_exploration_judge_input,
    build_instruction_judge_input,
    build_reasoning_judge_input,
    build_requirement_judge_input,
    compute_capability_scores,
    detect_failure_modes,
    grade_deterministic,
    grade_graph_with_llm,
    grade_tool_use_with_llm,
    grade_trajectory,
    run_correctness_judge,
    run_llm_tool_use_judge,
)


# Axis judges: (build_fn, run_fn_name, axis_name, judge_phase, items_def, gate)
# We define these tuples to drive the judge loop generically.
# The run function is the generic _run_axis_judge in graders, imported separately.
from .graders import (
    _run_axis_judge,
    REQUIREMENT_ITEMS,
    REASONING_ITEMS,
    COMMUNICATION_ITEMS,
    INSTRUCTION_ITEMS,
    EXPLORATION_ITEMS,
    EXPLORATION_GATE,
    REQUIREMENT_JUDGE_SYSTEM_PROMPT,
    REASONING_JUDGE_SYSTEM_PROMPT,
    COMMUNICATION_JUDGE_SYSTEM_PROMPT,
    INSTRUCTION_JUDGE_SYSTEM_PROMPT,
    EXPLORATION_JUDGE_SYSTEM_PROMPT,
)

_AXIS_JUDGE_SPECS: list[dict[str, Any]] = [
    {
        "build_fn": build_requirement_judge_input,
        "system_prompt": REQUIREMENT_JUDGE_SYSTEM_PROMPT,
        "items_def": REQUIREMENT_ITEMS,
        "axis_name": "explicit_requirements",
        "judge_phase": "requirement_judge",
        "gate_item": None,
    },
    {
        "build_fn": build_reasoning_judge_input,
        "system_prompt": REASONING_JUDGE_SYSTEM_PROMPT,
        "items_def": REASONING_ITEMS,
        "axis_name": "synthesis_of_information",
        "judge_phase": "reasoning_judge",
        "gate_item": None,
    },
    {
        "build_fn": build_communication_judge_input,
        "system_prompt": COMMUNICATION_JUDGE_SYSTEM_PROMPT,
        "items_def": COMMUNICATION_ITEMS,
        "axis_name": "communication_quality",
        "judge_phase": "communication_judge",
        "gate_item": None,
    },
    {
        "build_fn": build_instruction_judge_input,
        "system_prompt": INSTRUCTION_JUDGE_SYSTEM_PROMPT,
        "items_def": INSTRUCTION_ITEMS,
        "axis_name": "instruction_following",
        "judge_phase": "instruction_judge",
        "gate_item": None,
    },
    {
        "build_fn": build_exploration_judge_input,
        "system_prompt": EXPLORATION_JUDGE_SYSTEM_PROMPT,
        "items_def": EXPLORATION_ITEMS,
        "axis_name": "extra_exploration_quality",
        "judge_phase": "exploration_judge",
        "gate_item": EXPLORATION_GATE,
    },
]

FULL_JUDGE_PROFILE = "full"
ACCURACY_COVERAGE_JUDGE_PROFILE = "accuracy-coverage"


def _normalize_judge_profile(profile: str | None) -> str:
    value = str(profile or FULL_JUDGE_PROFILE).strip().lower() or FULL_JUDGE_PROFILE
    if value not in {FULL_JUDGE_PROFILE, ACCURACY_COVERAGE_JUDGE_PROFILE}:
        raise ValueError(f"unknown judge_profile: {profile}")
    return value


def _load_batch_summary(batch_dir: Path) -> list[dict[str, Any]]:
    """Load batch summary.json and return all output entries."""
    summary_path = batch_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"batch summary not found: {summary_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return summary.get("outputs") or []


def _find_batch_entry(
    batch_entries: list[dict[str, Any]],
    *,
    sample_id: str,
    candidate_id: str,
    qa_json_path: str,
) -> dict[str, Any] | None:
    """Find matching batch entry using multiple fallback strategies."""
    cid = str(candidate_id or "").strip()
    qa_path = Path(qa_json_path)

    # Strategy 1: exact candidate_id match
    for entry in batch_entries:
        if str(entry.get("candidate_id") or "").strip() == cid:
            return entry

    # Strategy 2: QA JSON parent directory name
    parent_name = qa_path.parent.name
    for entry in batch_entries:
        if str(entry.get("candidate_id") or "").strip() == parent_name:
            return entry

    # Strategy 3: match any entry whose output path references this sample_id
    sid = str(sample_id or "").strip()
    for entry in batch_entries:
        output = str(entry.get("output") or "")
        if sid.replace(":", "_") in output or sid in output:
            return entry

    return None


def _load_run_record(output_path: str) -> dict[str, Any]:
    """Load a candidate_XX_answers.json file."""
    path = Path(output_path)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _load_run_entries_from_dir(run_dir: Path) -> list[dict[str, Any]]:
    summary_path = run_dir / "summary.json"
    entries: list[dict[str, Any]] = []
    seen_outputs: set[str] = set()
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        raw_outputs = summary.get("outputs")
        if isinstance(raw_outputs, list):
            for entry in raw_outputs:
                if not isinstance(entry, dict):
                    continue
                output_path = Path(str(entry.get("output") or "")).expanduser()
                record = _load_run_record(str(output_path))
                qa_json_path = str(entry.get("qa_json") or record.get("qa_json") or "").strip()
                if not qa_json_path:
                    continue
                resolved_output = str(output_path.resolve())
                if resolved_output in seen_outputs:
                    continue
                seen_outputs.add(resolved_output)
                entries.append(
                    {
                        "candidate_id": str(entry.get("candidate_id") or record.get("candidate_id") or "").strip(),
                        "qa_json_path": qa_json_path,
                        "output": str(output_path),
                    }
                )

    for output_path in sorted(run_dir.glob("candidate_*/run_record.json")):
        record = _load_run_record(str(output_path))
        qa_json_path = str(record.get("qa_json") or "").strip()
        if not qa_json_path:
            continue
        resolved_output = str(output_path.resolve())
        if resolved_output in seen_outputs:
            continue
        seen_outputs.add(resolved_output)
        entries.append(
            {
                "candidate_id": str(record.get("candidate_id") or output_path.parent.name).strip(),
                "qa_json_path": qa_json_path,
                "output": str(output_path),
            }
        )
    if entries:
        return entries

    for output_path in sorted(run_dir.glob("*_answers.json")):
        record = _load_run_record(str(output_path))
        qa_json_path = str(record.get("qa_json") or "").strip()
        if not qa_json_path:
            continue
        entries.append(
            {
                "candidate_id": str(record.get("candidate_id") or "").strip(),
                "qa_json_path": qa_json_path,
                "output": str(output_path),
            }
        )
    return entries


def _load_run_summary(run_dir: str) -> dict[str, Any] | None:
    """Load run_summary.json from an agentic run directory."""
    path = Path(run_dir) / "run_summary.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_agentic_trajectory(run_dir: str) -> list[dict[str, Any]]:
    """Load trajectory.jsonl from an agentic run directory."""
    traj_path = Path(run_dir) / "trajectory.jsonl"
    return load_trajectory(traj_path)


# ---------------------------------------------------------------------------
# Single-setting grading
# ---------------------------------------------------------------------------

def _grade_one_setting(
    sample,
    answer_text: str,
    *,
    setting: str,
    norm_flags: list[str],
    do_judge: bool,
    judge_model: str,
    judge_base_url: str,
    judge_api_key: str,
    judge_timeout: float,
    judge_profile: str = FULL_JUDGE_PROFILE,
    trajectory: list[dict[str, Any]] | None = None,
    run_summary: dict[str, Any] | None = None,
    max_agent_turns: int = 12,
) -> EvaluationResult:
    """Run full grading pipeline for one setting (direct_vision or full_agent).

    Returns a single EvaluationResult.
    """
    review_flags: list[str] = list(norm_flags)
    normalized_judge_profile = _normalize_judge_profile(judge_profile)

    # Token usage phases: graph, correctness, each axis judge, tool_use
    token_usage_by_phase: dict[str, Any] = {
        "graph_judge": empty_token_usage_summary(),
        "correctness_judge": empty_token_usage_summary(),
        "requirement_judge": empty_token_usage_summary(),
        "reasoning_judge": empty_token_usage_summary(),
        "communication_judge": empty_token_usage_summary(),
        "instruction_judge": empty_token_usage_summary(),
        "exploration_judge": empty_token_usage_summary(),
        "tool_use_judge": empty_token_usage_summary(),
    }

    # 1. Deterministic → RuleDiagnostics
    rule = grade_deterministic(
        sample, answer_text,
        setting=setting,
        trajectory=trajectory,
        run_summary=run_summary,
        max_agent_turns=max_agent_turns,
    )

    # 2. Graph → GraphJudgeResult (coverage only)
    with collect_token_usage() as graph_token_calls:
        graph, graph_flags = grade_graph_with_llm(
            sample, answer_text,
            model=judge_model,
            base_url=judge_base_url,
            api_key=judge_api_key,
            timeout=judge_timeout,
            matched_reference_ids=rule.matched_reference_ids,
        )
    token_usage_by_phase["graph_judge"] = summarize_token_usage(graph_token_calls)
    review_flags.extend(graph_flags)

    # 3. Trajectory (internal)
    traj_diag = grade_trajectory(trajectory)

    # 4. Correctness judge
    correctness_result = None
    correctness_status, correctness_input = build_correctness_judge_input(sample, answer_text)
    if do_judge and correctness_status == "ready":
        with collect_token_usage() as correctness_token_calls:
            correctness_result = run_correctness_judge(
                correctness_input,
                model=judge_model,
                base_url=judge_base_url,
                api_key=judge_api_key,
                timeout=judge_timeout,
            )
        token_usage_by_phase["correctness_judge"] = summarize_token_usage(correctness_token_calls)
        if correctness_result is None:
            review_flags.append("correctness_judge_failed")

    # 5-9. Five axis judges
    axis_results: dict[str, Any] = {}
    for spec in _AXIS_JUDGE_SPECS:
        phase = spec["judge_phase"]
        result = None
        if normalized_judge_profile == FULL_JUDGE_PROFILE:
            status, judge_input = spec["build_fn"](sample, answer_text)
            if do_judge and status == "ready":
                with collect_token_usage() as axis_token_calls:
                    result = _run_axis_judge(
                        judge_input=judge_input,
                        system_prompt=spec["system_prompt"],
                        model=judge_model,
                        base_url=judge_base_url,
                        api_key=judge_api_key,
                        timeout=judge_timeout,
                        judge_phase=phase,
                        items_def=spec["items_def"],
                        axis_name=spec["axis_name"],
                        gate_item=spec["gate_item"],
                    )
                token_usage_by_phase[phase] = summarize_token_usage(axis_token_calls)
                if result is None:
                    review_flags.append(f"{phase}_failed")
        axis_results[spec["axis_name"]] = result

    # 10. Tool-use judge (full_agent only)
    tool_use_result = None
    if (
        normalized_judge_profile == FULL_JUDGE_PROFILE
        and setting == "full_agent"
        and trajectory
        and do_judge
    ):
        with collect_token_usage() as tool_use_token_calls:
            tool_use_result = grade_tool_use_with_llm(
                sample, answer_text,
                trajectory=trajectory,
                model=judge_model,
                base_url=judge_base_url,
                api_key=judge_api_key,
                timeout=judge_timeout,
            )
        token_usage_by_phase["tool_use_judge"] = summarize_token_usage(tool_use_token_calls)
        if tool_use_result is None and rule.has_judgeable_tool_actions:
            review_flags.append("tool_use_judge_skipped_or_failed")

    # 11. Assemble axis_scores (6 axes)
    use_of_refs = _compute_use_of_references(
        required_evidence_nodes=sample.required_evidence_nodes,
        required_reference_ids=sample.required_reference_ids,
        witness_evidence_coverage=graph.witness_evidence_coverage,
        required_reference_coverage=rule.required_reference_coverage,
    )
    axis_scores: dict[str, float | None] = {
        "use_of_references": use_of_refs,
        "explicit_requirements": axis_results["explicit_requirements"].axis_score if axis_results.get("explicit_requirements") else None,
        "synthesis_of_information": axis_results["synthesis_of_information"].axis_score if axis_results.get("synthesis_of_information") else None,
        "communication_quality": axis_results["communication_quality"].axis_score if axis_results.get("communication_quality") else None,
        "instruction_following": axis_results["instruction_following"].axis_score if axis_results.get("instruction_following") else None,
        "extra_exploration_quality": axis_results["extra_exploration_quality"].axis_score if axis_results.get("extra_exploration_quality") else None,
    }

    # 12. is_correct from correctness judge
    if correctness_result is not None:
        is_correct = correctness_result.final_claim_correct
    elif not rule.has_final_answer:
        is_correct = False
    else:
        is_correct = None

    # 13. Capability scores
    cap = compute_capability_scores(
        rule=rule,
        graph=graph,
        axis_scores=axis_scores,
        tool_use_result=tool_use_result,
    )

    # 14. Failure modes
    failures = detect_failure_modes(rule, graph, is_correct=is_correct, setting=setting)
    if failures:
        review_flags.extend(failures)

    # 15. Build llm_judge composite
    llm_judge: dict[str, Any] = {
        "graph": graph.to_dict(),
        "correctness": correctness_result.to_dict() if correctness_result else None,
        "requirement": axis_results["explicit_requirements"].to_dict() if axis_results.get("explicit_requirements") else None,
        "reasoning": axis_results["synthesis_of_information"].to_dict() if axis_results.get("synthesis_of_information") else None,
        "communication": axis_results["communication_quality"].to_dict() if axis_results.get("communication_quality") else None,
        "instruction": axis_results["instruction_following"].to_dict() if axis_results.get("instruction_following") else None,
        "exploration": axis_results["extra_exploration_quality"].to_dict() if axis_results.get("extra_exploration_quality") else None,
        "tool_use": tool_use_result.to_dict() if tool_use_result else None,
        "axis_scores": axis_scores,
    }
    token_usage = dict(token_usage_by_phase)
    token_usage["overall"] = merge_token_usage_summaries(token_usage_by_phase.values())

    return EvaluationResult(
        sample_id=sample.sample_id,
        setting=setting,
        query_profile=sample.query_profile,
        answer_record={
            "answer_text": answer_text,
            "metadata": {"has_answer": bool(answer_text)},
        },
        is_correct=is_correct,
        rule=rule.to_dict(),
        llm_judge=llm_judge,
        token_usage=token_usage,
        capability_scores=cap.to_dict(),
        review_flags=review_flags,
    )


# ---------------------------------------------------------------------------
# Main evaluation runner
# ---------------------------------------------------------------------------

def run_evaluation(
    *,
    manifest_path: str | Path,
    batch_dir: str | Path,
    out_dir: str | Path,
    max_agent_turns: int = 12,
    include_direct: bool = True,
    include_full: bool = True,
    judge_model: str = "",
    judge_base_url: str = "",
    judge_api_key: str = "EMPTY",
    judge_timeout: float = 120.0,
    judge_profile: str = FULL_JUDGE_PROFILE,
) -> EvaluationAggregateSummary:
    """Run the full MVP evaluation pipeline.

    Args:
        manifest_path: Path to diagnostic_eval_manifest.json.
        batch_dir: Directory containing batch run outputs (summary.json + answer files).
        out_dir: Directory for evaluation outputs.
        max_agent_turns: Agent turn budget for tool_budget_exceeded detection.
        include_direct: Whether to evaluate direct_vision.
        include_full: Whether to evaluate full_agent.
        judge_model: Model name for LLM judges. If empty, all judges are skipped.
        judge_base_url: OpenAI-compatible base URL for LLM judges.
        judge_api_key: API key for LLM judges.
        judge_timeout: Timeout in seconds for each judge call.
        judge_profile: `full` runs all judges; `accuracy-coverage` runs only correctness and graph coverage.

    Returns:
        EvaluationAggregateSummary with all per-sample and aggregate results.
    """
    do_judge = bool(judge_model and judge_base_url)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    batch_entries = _load_batch_summary(Path(batch_dir))
    out_path = Path(out_dir)
    eval_out = out_path / "evaluation"
    eval_out.mkdir(parents=True, exist_ok=True)

    all_results: list[EvaluationResult] = []
    all_samples: list[dict[str, Any]] = []
    review_queue: list[dict[str, Any]] = []
    case_study_candidates: list[dict[str, Any]] = []

    for entry in manifest:
        qa_path = Path(entry["qa_json_path"])
        cid = entry.get("candidate_id", "")

        if not qa_path.is_file():
            review_queue.append({"sample_id": entry.get("sample_id", ""), "reason": "qa_json_not_found"})
            continue

        # 1. Normalize sample
        sample_results = load_samples_from_qa_json(qa_path, candidate_id=cid if cid else None)
        if not sample_results:
            review_queue.append({"sample_id": entry.get("sample_id", ""), "reason": "normalization_failed"})
            continue

        for sample, norm_flags in sample_results:
            sample_dict = sample.to_dict()
            sample_dict["normalization_flags"] = norm_flags
            all_samples.append(sample_dict)

            # Reject samples with old ref_* format
            if "invalid_qa_reference_contract" in norm_flags:
                review_queue.append({
                    "sample_id": sample.sample_id,
                    "reason": "invalid_qa_reference_contract",
                    "invalid_ref_ids_detail": "QA payload uses old ref_* format instead of QA-local image_N/table_N",
                })
                continue

            # 2. Look up batch outputs
            batch_record = _find_batch_entry(
                batch_entries,
                sample_id=sample.sample_id,
                candidate_id=sample.candidate_id,
                qa_json_path=str(qa_path),
            )

            if batch_record is None:
                review_queue.append({"sample_id": sample.sample_id, "reason": "no_batch_output"})
                continue

            run_data = _load_run_record(batch_record["output"])
            if not run_data:
                review_queue.append({"sample_id": sample.sample_id, "reason": "run_record_unreadable"})
                continue

            # 3. Grade direct vision
            if include_direct:
                direct_answer = str(run_data.get("direct_answer") or "")
                direct_run_tokens = coerce_token_usage_summary(run_data.get("direct_token_usage"))
                direct_result = _grade_one_setting(
                    sample, direct_answer,
                    setting="direct_vision",
                    norm_flags=norm_flags,
                    do_judge=do_judge,
                    judge_model=judge_model,
                    judge_base_url=judge_base_url,
                    judge_api_key=judge_api_key,
                    judge_timeout=judge_timeout,
                    judge_profile=judge_profile,
                )
                # Enrich answer_record with source info
                direct_result = EvaluationResult(
                    sample_id=direct_result.sample_id,
                    setting=direct_result.setting,
                    query_profile=direct_result.query_profile,
                    answer_record={
                        "answer_text": direct_answer,
                        "source_file": batch_record.get("output", ""),
                        "run_dir": "",
                        "metadata": {
                            "has_answer": bool(direct_answer),
                            "run_token_usage": direct_run_tokens,
                        },
                    },
                    is_correct=direct_result.is_correct,
                    rule=direct_result.rule,
                    llm_judge=direct_result.llm_judge,
                    token_usage={
                        "run": direct_run_tokens,
                        "evaluation": direct_result.token_usage,
                        "overall": merge_token_usage_summaries([direct_run_tokens, direct_result.token_usage.get("overall")]),
                    },
                    capability_scores=direct_result.capability_scores,
                    review_flags=direct_result.review_flags,
                )
                all_results.append(direct_result)

            # 4. Grade full agent
            if include_full:
                agentic = run_data.get("agentic") or {}
                full_answer = ""
                full_run_dir = ""
                full_trajectory: list[dict[str, Any]] = []
                full_run_summary = None
                full_review_flags_extra: list[str] = []
                full_run_tokens = empty_token_usage_summary()

                if isinstance(agentic, dict):
                    final_answer = agentic.get("final_answer")
                    if isinstance(final_answer, dict):
                        full_answer = str(final_answer.get("text") or "")
                    elif isinstance(final_answer, str):
                        full_answer = final_answer

                    full_run_dir = str(agentic.get("run_dir") or "")
                    if full_run_dir:
                        full_trajectory = _load_agentic_trajectory(full_run_dir)
                        full_run_summary = _load_run_summary(full_run_dir)
                    if not full_trajectory:
                        inline_traj = agentic.get("trajectory")
                        if isinstance(inline_traj, list):
                            full_trajectory = inline_traj
                    full_run_tokens = coerce_token_usage_summary(agentic.get("token_usage"))
                else:
                    full_answer = str(run_data.get("agentic_error") or "")
                    full_review_flags_extra.append("agentic_error")

                full_norm_flags = list(norm_flags) + full_review_flags_extra

                full_result = _grade_one_setting(
                    sample, full_answer,
                    setting="full_agent",
                    norm_flags=full_norm_flags,
                    do_judge=do_judge,
                    judge_model=judge_model,
                    judge_base_url=judge_base_url,
                    judge_api_key=judge_api_key,
                    judge_timeout=judge_timeout,
                    judge_profile=judge_profile,
                    trajectory=full_trajectory,
                    run_summary=full_run_summary,
                    max_agent_turns=max_agent_turns,
                )
                full_result = EvaluationResult(
                    sample_id=full_result.sample_id,
                    setting=full_result.setting,
                    query_profile=full_result.query_profile,
                    answer_record={
                        "answer_text": full_answer,
                        "source_file": batch_record.get("output", ""),
                        "run_dir": full_run_dir,
                        "metadata": {
                            "has_answer": bool(full_answer),
                            "has_trajectory": bool(full_trajectory),
                            "has_run_summary": full_run_summary is not None,
                            "run_token_usage": full_run_tokens,
                        },
                    },
                    is_correct=full_result.is_correct,
                    rule=full_result.rule,
                    llm_judge=full_result.llm_judge,
                    token_usage={
                        "run": full_run_tokens,
                        "evaluation": full_result.token_usage,
                        "overall": merge_token_usage_summaries([full_run_tokens, full_result.token_usage.get("overall")]),
                    },
                    capability_scores=full_result.capability_scores,
                    review_flags=full_result.review_flags,
                )
                all_results.append(full_result)

                # 5. Case-study candidate detection
                depth = sample.query_profile.derivation_depth
                if depth == "deep_derivation":
                    rule_diag = RuleDiagnostics(**full_result.rule) if full_result.rule else None
                    if rule_diag and rule_diag.has_final_answer:
                        case_study_candidates.append({
                            "sample_id": sample.sample_id,
                            "reason": "deep_derivation_with_full_agent_answer",
                        })

    # 6. Aggregate
    aggregate = _build_aggregate(all_results, review_queue, case_study_candidates)

    # 7. Write outputs
    _write_jsonl(eval_out / "samples.jsonl", all_samples)
    _write_jsonl(eval_out / "results.jsonl", [r.to_dict() for r in all_results])
    _write_json(eval_out / "results.json", [r.to_dict() for r in all_results])
    (eval_out / "aggregate_summary.json").write_text(
        json.dumps(aggregate.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_jsonl(eval_out / "review_queue.json", review_queue)
    _write_jsonl(eval_out / "case_study_candidates.json", case_study_candidates)

    return aggregate


def run_evaluation_from_run_dir(
    *,
    run_dir: str | Path,
    out_dir: str | Path,
    max_agent_turns: int = 12,
    include_direct: bool = True,
    include_full: bool = True,
    judge_model: str = "",
    judge_base_url: str = "",
    judge_api_key: str = "EMPTY",
    judge_timeout: float = 120.0,
    judge_profile: str = FULL_JUDGE_PROFILE,
) -> EvaluationAggregateSummary:
    """Run evaluation directly from one run article directory.

    The run directory is expected to contain either:
    - summary.json + candidate output files, or
    - candidate_*/run_record.json, or
    - legacy *_answers.json files.
    """
    do_judge = bool(judge_model and judge_base_url)
    run_entries = _load_run_entries_from_dir(Path(run_dir))
    if not run_entries:
        raise FileNotFoundError(f"no run outputs found under {run_dir}")

    eval_out = Path(out_dir)
    eval_out.mkdir(parents=True, exist_ok=True)

    all_results: list[EvaluationResult] = []
    all_samples: list[dict[str, Any]] = []
    review_queue: list[dict[str, Any]] = []
    case_study_candidates: list[dict[str, Any]] = []

    for entry in run_entries:
        qa_path = Path(entry["qa_json_path"]).expanduser()
        cid = str(entry.get("candidate_id") or "").strip()

        if not qa_path.is_file():
            review_queue.append({"sample_id": cid, "reason": "qa_json_not_found"})
            continue

        sample_results = load_samples_from_qa_json(qa_path, candidate_id=cid if cid else None)
        if not sample_results:
            review_queue.append({"sample_id": cid, "reason": "normalization_failed"})
            continue

        run_data = _load_run_record(str(entry["output"]))
        if not run_data:
            review_queue.append({"sample_id": cid, "reason": "run_record_unreadable"})
            continue

        for sample, norm_flags in sample_results:
            sample_dict = sample.to_dict()
            sample_dict["normalization_flags"] = norm_flags
            all_samples.append(sample_dict)

            if "invalid_qa_reference_contract" in norm_flags:
                review_queue.append(
                    {
                        "sample_id": sample.sample_id,
                        "reason": "invalid_qa_reference_contract",
                        "invalid_ref_ids_detail": "QA payload uses old ref_* format instead of QA-local image_N/table_N",
                    }
                )
                continue

            if include_direct:
                direct_answer = str(run_data.get("direct_answer") or "")
                direct_run_tokens = coerce_token_usage_summary(run_data.get("direct_token_usage"))
                direct_result = _grade_one_setting(
                    sample,
                    direct_answer,
                    setting="direct_vision",
                    norm_flags=norm_flags,
                    do_judge=do_judge,
                    judge_model=judge_model,
                    judge_base_url=judge_base_url,
                    judge_api_key=judge_api_key,
                    judge_timeout=judge_timeout,
                    judge_profile=judge_profile,
                )
                direct_result = EvaluationResult(
                    sample_id=direct_result.sample_id,
                    setting=direct_result.setting,
                    query_profile=direct_result.query_profile,
                    answer_record={
                        "answer_text": direct_answer,
                        "source_file": str(entry["output"]),
                        "run_dir": "",
                        "metadata": {
                            "has_answer": bool(direct_answer),
                            "run_token_usage": direct_run_tokens,
                        },
                    },
                    is_correct=direct_result.is_correct,
                    rule=direct_result.rule,
                    llm_judge=direct_result.llm_judge,
                    token_usage={
                        "run": direct_run_tokens,
                        "evaluation": direct_result.token_usage,
                        "overall": merge_token_usage_summaries([direct_run_tokens, direct_result.token_usage.get("overall")]),
                    },
                    capability_scores=direct_result.capability_scores,
                    review_flags=direct_result.review_flags,
                )
                all_results.append(direct_result)

            if include_full:
                agentic = run_data.get("agentic") or {}
                full_answer = ""
                full_run_dir = ""
                full_trajectory: list[dict[str, Any]] = []
                full_run_summary = None
                full_review_flags_extra: list[str] = []
                full_run_tokens = empty_token_usage_summary()

                if isinstance(agentic, dict):
                    final_answer = agentic.get("final_answer")
                    if isinstance(final_answer, dict):
                        full_answer = str(final_answer.get("text") or "")
                    elif isinstance(final_answer, str):
                        full_answer = final_answer

                    full_run_dir = str(agentic.get("run_dir") or "")
                    if full_run_dir:
                        full_trajectory = _load_agentic_trajectory(full_run_dir)
                        full_run_summary = _load_run_summary(full_run_dir)
                    if not full_trajectory:
                        inline_traj = agentic.get("trajectory")
                        if isinstance(inline_traj, list):
                            full_trajectory = inline_traj
                    full_run_tokens = coerce_token_usage_summary(agentic.get("token_usage"))
                else:
                    full_answer = str(run_data.get("agentic_error") or "")
                    full_review_flags_extra.append("agentic_error")

                full_norm_flags = list(norm_flags) + full_review_flags_extra
                full_result = _grade_one_setting(
                    sample,
                    full_answer,
                    setting="full_agent",
                    norm_flags=full_norm_flags,
                    do_judge=do_judge,
                    judge_model=judge_model,
                    judge_base_url=judge_base_url,
                    judge_api_key=judge_api_key,
                    judge_timeout=judge_timeout,
                    judge_profile=judge_profile,
                    trajectory=full_trajectory,
                    run_summary=full_run_summary,
                    max_agent_turns=max_agent_turns,
                )
                full_result = EvaluationResult(
                    sample_id=full_result.sample_id,
                    setting=full_result.setting,
                    query_profile=full_result.query_profile,
                    answer_record={
                        "answer_text": full_answer,
                        "source_file": str(entry["output"]),
                        "run_dir": full_run_dir,
                        "metadata": {
                            "has_answer": bool(full_answer),
                            "has_trajectory": bool(full_trajectory),
                            "has_run_summary": full_run_summary is not None,
                            "run_token_usage": full_run_tokens,
                        },
                    },
                    is_correct=full_result.is_correct,
                    rule=full_result.rule,
                    llm_judge=full_result.llm_judge,
                    token_usage={
                        "run": full_run_tokens,
                        "evaluation": full_result.token_usage,
                        "overall": merge_token_usage_summaries([full_run_tokens, full_result.token_usage.get("overall")]),
                    },
                    capability_scores=full_result.capability_scores,
                    review_flags=full_result.review_flags,
                )
                all_results.append(full_result)

                if sample.query_profile.derivation_depth == "deep_derivation":
                    rule_diag = RuleDiagnostics(**full_result.rule) if full_result.rule else None
                    if rule_diag and rule_diag.has_final_answer:
                        case_study_candidates.append(
                            {
                                "sample_id": sample.sample_id,
                                "reason": "deep_derivation_with_full_agent_answer",
                            }
                        )

    aggregate = _build_aggregate(all_results, review_queue, case_study_candidates)
    _write_evaluation_outputs(
        eval_out,
        all_samples=all_samples,
        all_results=all_results,
        aggregate=aggregate,
        review_queue=review_queue,
        case_study_candidates=case_study_candidates,
        structured_output=True,
    )
    return aggregate


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------

def _get_axis_scores_from_llm_judge(llm_judge: Any) -> dict[str, float | None]:
    """Extract axis_scores from the new llm_judge structure."""
    if not isinstance(llm_judge, dict):
        return {}
    axis_scores = llm_judge.get("axis_scores")
    if isinstance(axis_scores, dict):
        return {k: v for k, v in axis_scores.items() if v is not None}
    return {}


def _build_aggregate(
    results: list[EvaluationResult],
    review_queue: list[dict[str, Any]],
    case_study_candidates: list[dict[str, Any]],
) -> EvaluationAggregateSummary:
    """Build aggregate summary from per-sample results."""

    by_sample: dict[str, dict[str, EvaluationResult]] = defaultdict(dict)
    for r in results:
        by_sample[r.sample_id][r.setting] = r

    overall_sample_count = len(by_sample)

    depth_buckets = ["shallow_derivation", "medium_derivation", "deep_derivation"]
    setting_summaries: dict[str, dict[str, Any]] = {
        "direct_vision": {"total_samples": 0},
        "full_agent": {"total_samples": 0},
    }
    derivation_depth_summary: dict[str, dict[str, Any]] = {}
    direct_vs_full_agent_delta: dict[str, dict[str, Any]] = {}
    failure_mode_counts: dict[str, int] = defaultdict(int)
    review_sample_ids: list[str] = [r["sample_id"] for r in review_queue]
    overall_token_usage = merge_token_usage_summaries(
        [(r.token_usage or {}).get("overall") for r in results]
    )
    token_usage_summary: dict[str, Any] = {
        "overall": overall_token_usage,
        "by_setting": {},
    }

    for depth in depth_buckets:
        depth_results = [
            r for r in results
            if r.query_profile.derivation_depth == depth
        ]
        if not depth_results:
            continue

        direct_in_depth = [r for r in depth_results if r.setting == "direct_vision"]
        full_in_depth = [r for r in depth_results if r.setting == "full_agent"]

        def _mean_rule(items: list[EvaluationResult], field: str) -> float:
            vals = [
                r.rule.get(field, 0)
                for r in items
                if isinstance(r.rule, dict)
            ]
            return round(sum(vals) / len(vals), 4) if vals else 0.0

        def _mean_graph(items: list[EvaluationResult], field: str) -> float | None:
            vals: list[float] = []
            for r in items:
                g = r.llm_judge.get("graph") if isinstance(r.llm_judge, dict) else {}
                if isinstance(g, dict) and g.get(field) is not None:
                    vals.append(float(g[field]))
            return round(sum(vals) / len(vals), 4) if vals else None

        direct_rule_means = {
            "required_reference_coverage": _mean_rule(direct_in_depth, "required_reference_coverage"),
        }
        full_rule_means = {
            "required_reference_coverage": _mean_rule(full_in_depth, "required_reference_coverage"),
        }
        direct_graph_means = {
            "witness_evidence_coverage": _mean_graph(direct_in_depth, "witness_evidence_coverage"),
            "intermediate_claim_coverage": _mean_graph(direct_in_depth, "intermediate_claim_coverage"),
        }
        full_graph_means = {
            "witness_evidence_coverage": _mean_graph(full_in_depth, "witness_evidence_coverage"),
            "intermediate_claim_coverage": _mean_graph(full_in_depth, "intermediate_claim_coverage"),
        }

        def _mean_axis_scores(items: list[EvaluationResult]) -> dict[str, float | None]:
            axis_vals: dict[str, list[float]] = {}
            for r in items:
                axis_scores = _get_axis_scores_from_llm_judge(r.llm_judge)
                for axis, val in axis_scores.items():
                    axis_vals.setdefault(axis, []).append(float(val))
            if not axis_vals:
                return {}
            return {axis: round(sum(vals) / len(vals), 4) for axis, vals in axis_vals.items()}

        direct_axis_means = _mean_axis_scores(direct_in_depth)
        full_axis_means = _mean_axis_scores(full_in_depth)

        depth_entry: dict[str, Any] = {
            "sample_count": len(depth_results) // 2 if direct_in_depth and full_in_depth else len(depth_results),
        }
        if direct_in_depth:
            depth_entry["direct_vision"] = {
                "rule_means": direct_rule_means,
                "graph_means": direct_graph_means,
            }
            if direct_axis_means:
                depth_entry["direct_vision"]["mean_axis_scores"] = direct_axis_means
        if full_in_depth:
            depth_entry["full_agent"] = {
                "rule_means": full_rule_means,
                "graph_means": full_graph_means,
            }
            if full_axis_means:
                depth_entry["full_agent"]["mean_axis_scores"] = full_axis_means
        derivation_depth_summary[depth] = depth_entry

        if direct_in_depth and full_in_depth:
            direct_ref = direct_rule_means.get("required_reference_coverage", 0.0)
            full_ref = full_rule_means.get("required_reference_coverage", 0.0)
            direct_ev = direct_graph_means.get("witness_evidence_coverage")
            full_ev = full_graph_means.get("witness_evidence_coverage")
            direct_ic = direct_graph_means.get("intermediate_claim_coverage")
            full_ic = full_graph_means.get("intermediate_claim_coverage")
            direct_vs_full_agent_delta[depth] = {
                "required_reference_coverage_delta": round(
                    full_ref - direct_ref, 4
                ),
                "witness_evidence_coverage_delta": (
                    round(full_ev - direct_ev, 4)
                    if full_ev is not None and direct_ev is not None else None
                ),
                "intermediate_claim_coverage_delta": (
                    round(full_ic - direct_ic, 4)
                    if full_ic is not None and direct_ic is not None else None
                ),
            }

    # Setting summaries
    for setting in ["direct_vision", "full_agent"]:
        setting_results = [r for r in results if r.setting == setting]
        setting_summaries[setting]["total_samples"] = len(setting_results)
        token_usage_summary["by_setting"][setting] = merge_token_usage_summaries(
            [(r.token_usage or {}).get("overall") for r in setting_results]
        )

    # Failure mode counts
    for r in results:
        for flag in r.review_flags:
            if flag not in ("standard_answer_from_final_claim_fallback", "empty_witness_node_ids",
                           "empty_standard_answer"):
                failure_mode_counts[flag] = failure_mode_counts.get(flag, 0) + 1

    # Diagnostics summary
    all_direct = [r for r in results if r.setting == "direct_vision"]
    all_full = [r for r in results if r.setting == "full_agent"]
    diagnostics_summary = {
        "direct_vision": {
            "mean_reference_coverage": _safe_mean([
                r.rule.get("required_reference_coverage", 0) if isinstance(r.rule, dict) else 0
                for r in all_direct
            ]),
            "mean_evidence_coverage": _safe_mean([
                r.llm_judge.get("graph", {}).get("witness_evidence_coverage", 0)
                if isinstance(r.llm_judge, dict) else 0
                for r in all_direct
            ]),
        },
        "full_agent": {
            "mean_reference_coverage": _safe_mean([
                r.rule.get("required_reference_coverage", 0) if isinstance(r.rule, dict) else 0
                for r in all_full
            ]),
            "mean_evidence_coverage": _safe_mean([
                r.llm_judge.get("graph", {}).get("witness_evidence_coverage", 0)
                if isinstance(r.llm_judge, dict) else 0
                for r in all_full
            ]),
        },
    }

    # Correct rate by setting
    def _correct_rate(items: list[EvaluationResult]) -> float | None:
        scorable = [r for r in items if r.is_correct is not None]
        if not scorable:
            return None
        return round(sum(1 for r in scorable if r.is_correct) / len(scorable), 4)

    correct_rate = {
        "direct_vision": _correct_rate(all_direct),
        "full_agent": _correct_rate(all_full),
    }

    # Mean axis scores by setting
    def _setting_mean_axes(items: list[EvaluationResult]) -> dict[str, float | None]:
        axis_vals: dict[str, list[float]] = {}
        for r in items:
            axis_scores = _get_axis_scores_from_llm_judge(r.llm_judge)
            for axis, val in axis_scores.items():
                axis_vals.setdefault(axis, []).append(float(val))
        if not axis_vals:
            return {}
        return {axis: round(sum(vals) / len(vals), 4) for axis, vals in axis_vals.items()}

    mean_axis_scores = {
        "direct_vision": _setting_mean_axes(all_direct),
        "full_agent": _setting_mean_axes(all_full),
    }

    # --- Capability analysis ---

    capability_heads = [
        "figure_grounding", "scientific_reasoning", "report_quality",
        "tool_use_quality", "extra_exploration",
    ]

    def _mean_cap(items: list[EvaluationResult], head: str) -> float | None:
        vals = [
            r.capability_scores[head]
            for r in items
            if isinstance(r.capability_scores, dict) and r.capability_scores.get(head) is not None
        ]
        return round(sum(vals) / len(vals), 4) if vals else None

    def _non_null_count(items: list[EvaluationResult], head: str) -> int:
        return sum(
            1 for r in items
            if isinstance(r.capability_scores, dict) and r.capability_scores.get(head) is not None
        )

    # Overall capability summary by setting
    capability_summary: dict[str, Any] = {}
    for setting in ["direct_vision", "full_agent"]:
        setting_items = [r for r in results if r.setting == setting]
        means: dict[str, float | None] = {}
        counts: dict[str, int] = {}
        for head in capability_heads:
            means[head] = _mean_cap(setting_items, head)
            counts[head] = _non_null_count(setting_items, head)
        capability_summary[setting] = {
            "mean_capability_scores": means,
            "non_null_capability_counts": counts,
        }

    # Capability depth summary by derivation_depth × setting
    capability_depth_summary: dict[str, Any] = {}
    for depth in depth_buckets:
        depth_items = [r for r in results if r.query_profile.derivation_depth == depth]
        if not depth_items:
            continue
        depth_entry: dict[str, Any] = {}
        for setting in ["direct_vision", "full_agent"]:
            setting_items = [r for r in depth_items if r.setting == setting]
            means: dict[str, float | None] = {}
            counts: dict[str, int] = {}
            for head in capability_heads:
                means[head] = _mean_cap(setting_items, head)
                counts[head] = _non_null_count(setting_items, head)
            depth_entry[setting] = {
                "mean_capability_scores": means,
                "non_null_capability_counts": counts,
            }
        capability_depth_summary[depth] = depth_entry

    # Capability delta summary: full_agent - direct_vision per depth bucket
    capability_delta_summary: dict[str, Any] = {}
    for depth in depth_buckets:
        depth_items = [r for r in results if r.query_profile.derivation_depth == depth]
        if not depth_items:
            continue
        direct_items = [r for r in depth_items if r.setting == "direct_vision"]
        full_items = [r for r in depth_items if r.setting == "full_agent"]
        deltas: dict[str, float | None] = {}
        for head in capability_heads:
            direct_mean = _mean_cap(direct_items, head)
            full_mean = _mean_cap(full_items, head)
            if direct_mean is not None and full_mean is not None:
                deltas[head] = round(full_mean - direct_mean, 4)
            else:
                deltas[head] = None
        if direct_items and full_items:
            capability_delta_summary[depth] = deltas

    return EvaluationAggregateSummary(
        overall_sample_count=overall_sample_count,
        setting_summaries=setting_summaries,
        derivation_depth_summary=derivation_depth_summary,
        direct_vs_full_agent_delta=direct_vs_full_agent_delta,
        diagnostics_summary=diagnostics_summary,
        correct_rate=correct_rate,
        mean_axis_scores=mean_axis_scores,
        token_usage_summary=token_usage_summary,
        failure_mode_counts=dict(failure_mode_counts),
        review_sample_ids=review_sample_ids,
        case_study_candidate_ids=[c["sample_id"] for c in case_study_candidates],
        capability_summary=capability_summary,
        capability_depth_summary=capability_depth_summary,
        capability_delta_summary=capability_delta_summary,
    )


def _safe_mean(vals: list[float]) -> float:
    """Mean with safe zero division. Returns 0.0 for empty list."""
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def _candidate_id_from_sample_id(sample_id: str) -> str:
    head, sep, tail = str(sample_id or "").rpartition(":")
    if sep and tail:
        return tail
    return str(sample_id or "").strip() or "unknown_candidate"


def _write_evaluation_outputs(
    eval_out: Path,
    *,
    all_samples: list[dict[str, Any]],
    all_results: list[EvaluationResult],
    aggregate: EvaluationAggregateSummary,
    review_queue: list[dict[str, Any]],
    case_study_candidates: list[dict[str, Any]],
    structured_output: bool = False,
) -> None:
    _write_jsonl(eval_out / "samples.jsonl", all_samples)
    _write_jsonl(eval_out / "results.jsonl", [r.to_dict() for r in all_results])
    _write_json(eval_out / "results.json", [r.to_dict() for r in all_results])
    (eval_out / "aggregate_summary.json").write_text(
        json.dumps(aggregate.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_jsonl(eval_out / "review_queue.json", review_queue)
    _write_jsonl(eval_out / "case_study_candidates.json", case_study_candidates)

    if not structured_output:
        return

    grouped: dict[str, list[EvaluationResult]] = defaultdict(list)
    for result in all_results:
        grouped[_candidate_id_from_sample_id(result.sample_id)].append(result)
    for candidate_id, items in grouped.items():
        candidate_dir = eval_out / candidate_id
        candidate_dir.mkdir(parents=True, exist_ok=True)
        for item in items:
            _write_json(candidate_dir / f"{item.setting}.json", item.to_dict())


def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    """Write a list of dicts as JSONL."""
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _write_json(path: Path, payload: Any) -> None:
    """Write a JSON payload with indentation for human inspection."""
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


__all__ = ["run_evaluation", "run_evaluation_from_run_dir"]
