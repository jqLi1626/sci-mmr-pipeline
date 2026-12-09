from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


_BATCH_NAME_RE = re.compile(r"^(?P<run_model>.+?)-agentic-(?P<judge_model>.+)-(?P<timestamp>\d{8}_\d{6})$")
_AXIS_KEYS = (
    "use_of_references",
    "explicit_requirements",
    "synthesis_of_information",
    "communication_quality",
    "instruction_following",
    "extra_exploration_quality",
)
_JUDGE_WITH_ITEMS = (
    "requirement",
    "reasoning",
    "communication",
    "instruction",
    "exploration",
    "correctness",
)
_CAPABILITY_KEYS = (
    "figure_grounding",
    "scientific_reasoning",
    "report_quality",
    "tool_use_quality",
    "extra_exploration",
)


def _read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _write_csv(path: Path, *, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _json_text(value: Any) -> str:
    if value is None:
        return ""
    return json.dumps(value, ensure_ascii=False)


def _safe_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _parse_batch_name(batch_root: Path) -> tuple[str, str]:
    match = _BATCH_NAME_RE.match(batch_root.name)
    if not match:
        raise ValueError(f"unsupported evaluation batch name: {batch_root.name}")
    return match.group("run_model"), match.group("judge_model")


def _infer_candidate_id(sample_id: str, answer_record: dict[str, Any]) -> str:
    source_path = str(answer_record.get("source_file") or "").strip()
    if source_path:
        source_name = Path(source_path).name
        if source_name.startswith("candidate_"):
            return Path(source_path).parent.name if source_name == "run_record.json" else source_name.split("_answers.json", 1)[0]
    if ":" in sample_id:
        return sample_id.rsplit(":", 1)[-1]
    return ""


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_max_agent_turns(run_dir_text: str, cache: dict[str, Any]) -> Any:
    run_dir = str(run_dir_text or "").strip()
    if not run_dir:
        return ""
    cached = cache.get(run_dir)
    if cached is not None:
        return cached

    summary_path = Path(run_dir) / "run_summary.json"
    if not summary_path.is_file():
        cache[run_dir] = ""
        return ""
    summary = _safe_dict(_load_json(summary_path))
    value = summary.get("max_successful_env_actions")
    if value is None:
        value = _safe_dict(summary.get("interaction_stats")).get("max_successful_env_actions", "")
    cache[run_dir] = value
    return value


def _build_base_row(fieldnames: list[str]) -> dict[str, Any]:
    return {field: "" for field in fieldnames}


def _set_prefixed_item_scores(
    row: dict[str, Any],
    *,
    prefix: str,
    item_scores: dict[str, Any],
) -> None:
    for item_key, entry in item_scores.items():
        if not isinstance(entry, dict):
            continue
        score_key = f"{prefix}_{item_key}_score"
        label_key = f"{prefix}_{item_key}_label"
        if score_key in row:
            row[score_key] = entry.get("numeric_score", "")
        if label_key in row:
            row[label_key] = entry.get("raw_label", "")


def _set_token_usage_fields(row: dict[str, Any], token_usage: dict[str, Any]) -> None:
    for prefix in ("run", "evaluation", "overall"):
        part = _safe_dict(token_usage.get(prefix))
        total = _safe_dict(part.get("total"))
        row[f"{prefix}_input_tokens"] = total.get("input_tokens", "")
        row[f"{prefix}_output_tokens"] = total.get("output_tokens", "")
        row[f"{prefix}_total_tokens"] = total.get("total_tokens", "")
        row[f"{prefix}_call_count"] = part.get("call_count", "")


def _set_article_aggregate_fields(row: dict[str, Any], aggregate: dict[str, Any]) -> None:
    row["article_overall_sample_count"] = aggregate.get("overall_sample_count", "")

    setting_summaries = _safe_dict(aggregate.get("setting_summaries"))
    full_agent_summary = _safe_dict(setting_summaries.get("full_agent"))
    row["article_full_agent_total_samples"] = full_agent_summary.get("total_samples", "")

    correct_rate = _safe_dict(aggregate.get("correct_rate"))
    row["article_full_agent_correct_rate"] = correct_rate.get("full_agent", "")

    diagnostics = _safe_dict(_safe_dict(aggregate.get("diagnostics_summary")).get("full_agent"))
    row["article_full_agent_mean_reference_coverage"] = diagnostics.get("mean_reference_coverage", "")
    row["article_full_agent_mean_evidence_coverage"] = diagnostics.get("mean_evidence_coverage", "")

    row["article_failure_mode_counts_json"] = _json_text(aggregate.get("failure_mode_counts", {}))
    row["article_review_sample_ids_json"] = _json_text(aggregate.get("review_sample_ids", []))
    row["article_case_study_candidate_ids_json"] = _json_text(aggregate.get("case_study_candidate_ids", []))

    token_summary = _safe_dict(_safe_dict(aggregate.get("token_usage_summary")).get("overall"))
    token_total = _safe_dict(token_summary.get("total"))
    row["article_token_total_tokens"] = token_total.get("total_tokens", "")
    row["article_token_call_count"] = token_summary.get("call_count", "")

    mean_axis_scores = _safe_dict(_safe_dict(aggregate.get("mean_axis_scores")).get("full_agent"))
    for axis_key in _AXIS_KEYS:
        row[f"article_full_agent_axis_{axis_key}"] = mean_axis_scores.get(axis_key, "")

    capability_summary = _safe_dict(_safe_dict(aggregate.get("capability_summary")).get("full_agent"))
    mean_capability_scores = _safe_dict(capability_summary.get("mean_capability_scores"))
    for capability_key in _CAPABILITY_KEYS:
        row[f"article_full_agent_capability_{capability_key}"] = mean_capability_scores.get(capability_key, "")


def _flatten_result(
    *,
    fieldnames: list[str],
    batch_root: Path,
    batch_summary_path: Path,
    run_model: str,
    judge_model: str,
    discipline: str,
    article: str,
    results_json_path: Path,
    aggregate_summary_path: Path,
    result: dict[str, Any],
    aggregate_summary: dict[str, Any],
    max_turns_cache: dict[str, Any],
) -> dict[str, Any]:
    row = _build_base_row(fieldnames)

    sample_id = str(result.get("sample_id") or "").strip()
    answer_record = _safe_dict(result.get("answer_record"))
    answer_metadata = _safe_dict(answer_record.get("metadata"))
    llm_judge = _safe_dict(result.get("llm_judge"))
    rule = _safe_dict(result.get("rule"))
    query_profile = _safe_dict(result.get("query_profile"))
    token_usage = _safe_dict(result.get("token_usage"))
    capability_scores = _safe_dict(result.get("capability_scores"))
    review_flags = _safe_list(result.get("review_flags"))
    answer_text = str(answer_record.get("answer_text") or "")
    run_dir = str(answer_record.get("run_dir") or "").strip()

    row.update(
        {
            "eval_batch_name": batch_root.name,
            "eval_batch_root": str(batch_root.resolve()),
            "batch_summary_path": str(batch_summary_path.resolve()),
            "run_model": run_model,
            "judge_model": judge_model,
            "max_agent_turns": _load_max_agent_turns(run_dir, max_turns_cache),
            "discipline": discipline,
            "article": article,
            "sample_id": sample_id,
            "candidate_id": _infer_candidate_id(sample_id, answer_record),
            "setting": str(result.get("setting") or "").strip(),
            "source_file": str(answer_record.get("source_file") or "").strip(),
            "run_dir": run_dir,
            "results_json_path": str(results_json_path.resolve()),
            "aggregate_summary_path": str(aggregate_summary_path.resolve()),
            "query_profile_derivation_depth": query_profile.get("derivation_depth", ""),
            "query_profile_evidence_breadth": query_profile.get("evidence_breadth", ""),
            "query_profile_support_openness": query_profile.get("support_openness", ""),
            "is_correct": result.get("is_correct", ""),
            "review_flags_count": len(review_flags),
            "review_flags_json": _json_text(review_flags),
            "answer_has_answer": answer_metadata.get("has_answer", ""),
            "answer_has_trajectory": answer_metadata.get("has_trajectory", ""),
            "answer_has_run_summary": answer_metadata.get("has_run_summary", ""),
            "answer_text_length": len(answer_text),
            "answer_text": answer_text,
            "rule_has_final_answer": rule.get("has_final_answer", ""),
            "rule_format_valid": rule.get("format_valid", ""),
            "rule_required_reference_coverage": rule.get("required_reference_coverage", ""),
            "rule_has_required_intermediate_claims": rule.get("has_required_intermediate_claims", ""),
            "rule_has_judgeable_tool_actions": rule.get("has_judgeable_tool_actions", ""),
            "rule_matched_reference_ids_json": _json_text(rule.get("matched_reference_ids", [])),
            "rule_missing_reference_ids_json": _json_text(rule.get("missing_reference_ids", [])),
        }
    )

    graph = _safe_dict(llm_judge.get("graph"))
    row["graph_witness_evidence_coverage"] = graph.get("witness_evidence_coverage", "")
    row["graph_intermediate_claim_coverage"] = graph.get("intermediate_claim_coverage", "")
    row["graph_matched_evidence_node_ids_json"] = _json_text(graph.get("matched_evidence_node_ids", []))
    row["graph_missing_evidence_node_ids_json"] = _json_text(graph.get("missing_evidence_node_ids", []))
    row["graph_matched_intermediate_claim_node_ids_json"] = _json_text(
        graph.get("matched_intermediate_claim_node_ids", [])
    )
    row["graph_missing_intermediate_claim_node_ids_json"] = _json_text(
        graph.get("missing_intermediate_claim_node_ids", [])
    )
    row["graph_judge_rationale"] = graph.get("judge_rationale", "")

    correctness = _safe_dict(llm_judge.get("correctness"))
    row["correctness_final_claim_correct"] = correctness.get("final_claim_correct", "")
    row["correctness_judge_rationale"] = correctness.get("judge_rationale", "")

    tool_use = _safe_dict(llm_judge.get("tool_use"))
    row["tool_use_judged_tool_action_count"] = tool_use.get("judged_tool_action_count", "")
    row["tool_use_useful_score_sum"] = tool_use.get("useful_score_sum", "")
    row["tool_use_quality_score"] = tool_use.get("tool_use_quality", "")
    row["tool_use_judge_rationale"] = tool_use.get("judge_rationale", "")
    row["tool_use_judged_steps_json"] = _json_text(tool_use.get("judged_steps", []))

    axis_scores = _safe_dict(llm_judge.get("axis_scores"))
    for axis_key in _AXIS_KEYS:
        row[f"axis_{axis_key}"] = axis_scores.get(axis_key, "")

    for judge_name in _JUDGE_WITH_ITEMS:
        judge_result = _safe_dict(llm_judge.get(judge_name))
        item_scores = _safe_dict(judge_result.get("item_scores"))
        _set_prefixed_item_scores(row, prefix=judge_name, item_scores=item_scores)
        if judge_name != "correctness":
            row[f"{judge_name}_axis_score"] = judge_result.get("axis_score", "")

    for capability_key in _CAPABILITY_KEYS:
        row[f"capability_{capability_key}"] = capability_scores.get(capability_key, "")

    _set_token_usage_fields(row, token_usage)
    _set_article_aggregate_fields(row, aggregate_summary)
    return row


def _collect_batch_rows(fieldnames: list[str], batch_root: Path) -> list[dict[str, Any]]:
    if not batch_root.is_dir():
        raise FileNotFoundError(f"batch root not found: {batch_root}")

    batch_summary_path = batch_root / "summary.json"
    if not batch_summary_path.is_file():
        raise FileNotFoundError(f"batch summary not found: {batch_summary_path}")

    run_model, judge_model = _parse_batch_name(batch_root)
    batch_summary = _safe_dict(_load_json(batch_summary_path))
    items = _safe_list(batch_summary.get("items"))

    rows: list[dict[str, Any]] = []
    max_turns_cache: dict[str, Any] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        discipline = str(item.get("discipline") or "").strip()
        article = str(item.get("article") or "").strip()
        output_dir = Path(str(item.get("output_dir") or "")).expanduser()
        aggregate_summary_path = Path(str(item.get("aggregate_summary_path") or "")).expanduser()
        results_json_path = output_dir / "results.json"

        if not results_json_path.is_file():
            raise FileNotFoundError(f"results.json not found: {results_json_path}")
        if not aggregate_summary_path.is_file():
            raise FileNotFoundError(f"aggregate summary not found: {aggregate_summary_path}")

        results = _safe_list(_load_json(results_json_path))
        aggregate_summary = _safe_dict(_load_json(aggregate_summary_path))
        for result in results:
            if not isinstance(result, dict):
                continue
            rows.append(
                _flatten_result(
                    fieldnames=fieldnames,
                    batch_root=batch_root,
                    batch_summary_path=batch_summary_path,
                    run_model=run_model,
                    judge_model=judge_model,
                    discipline=discipline,
                    article=article,
                    results_json_path=results_json_path,
                    aggregate_summary_path=aggregate_summary_path,
                    result=result,
                    aggregate_summary=aggregate_summary,
                    max_turns_cache=max_turns_cache,
                )
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Combine an existing detailed evaluation CSV with additional evaluation batch directories."
    )
    parser.add_argument(
        "--base-csv",
        type=Path,
        required=True,
        help="Existing detailed evaluation CSV used as the starting rows and canonical schema.",
    )
    parser.add_argument(
        "--batch-root",
        type=Path,
        nargs="+",
        required=True,
        help="One or more new evaluation batch directories like <run>-agentic-<judge>-<timestamp>.",
    )
    parser.add_argument("--out-csv", type=Path, required=True, help="Path to write the combined CSV.")
    args = parser.parse_args()

    fieldnames, base_rows = _read_csv_rows(args.base_csv)
    if not fieldnames:
        raise ValueError(f"no fieldnames found in base csv: {args.base_csv}")

    combined_rows = list(base_rows)
    seen_batch_roots: set[Path] = set()
    new_row_count = 0
    for batch_root in args.batch_root:
        resolved = batch_root.expanduser().resolve()
        if resolved in seen_batch_roots:
            continue
        seen_batch_roots.add(resolved)
        batch_rows = _collect_batch_rows(fieldnames, resolved)
        combined_rows.extend(batch_rows)
        new_row_count += len(batch_rows)

    _write_csv(args.out_csv, fieldnames=fieldnames, rows=combined_rows)

    print(args.out_csv)
    print(f"base_rows={len(base_rows)}")
    print(f"new_rows={new_row_count}")
    print(f"combined_rows={len(combined_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
