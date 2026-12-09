"""Deterministic, graph, correctness, axis, tool-use, and capability graders for MVP evaluation.

Graph grading uses LLM node-level judgment with rule-based fallback (coverage only).
Correctness judge is independent — sole source of is_correct.
Five axis judges (requirement, reasoning, communication, instruction, exploration)
each use fixed sub-item binary/ternary judgment with code aggregation.
Tool-use grading uses LLM per-step usefulness judgment.
Deterministic and trajectory grading remain pure rule-based.
"""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from scimmr.inference.core.token_usage import extract_response_token_usage, record_token_usage

from .evaluation_schemas import (
    AxisJudgeResult,
    CapabilityScores,
    CorrectnessJudgeResult,
    EvaluationSample,
    GraphJudgeResult,
    LLMAxisJudgeInput,
    LLMCorrectnessJudgeInput,
    LLMGraphJudgeInput,
    LLMToolUseJudgeInput,
    RuleDiagnostics,
    ToolUseJudgeResult,
    TrajectoryDiagnostics,
)


# ---------------------------------------------------------------------------
# Judge output constraints
# ---------------------------------------------------------------------------

_COMPACT_JSON_JUDGE_RULES = (
    "COMPACT OUTPUT RULES:\n"
    "1. Output exactly one JSON object and nothing else.\n"
    "2. Consider the full input carefully before assigning labels.\n"
    "3. Do not restate or quote the question, answer, hints, evidence, or input.\n"
    "4. Use only the keys shown in the schema example.\n"
    "5. Each judgment entry should contain only the schema-required keys.\n"
    '6. judge_rationale must be "" or one short sentence of at most 30 words.\n\n'
)

_GRAPH_JUDGE_MAX_TOKENS = 8192
_AXIS_JUDGE_MAX_TOKENS = 8192
_CORRECTNESS_JUDGE_MAX_TOKENS = 4096
_TOOL_USE_JUDGE_MAX_TOKENS = 8192


# ---------------------------------------------------------------------------
# Heuristic helpers
# ---------------------------------------------------------------------------

def _normalize_text(text: str) -> str:
    return str(text or "").strip().lower()


def _text_contains_any(text: str, candidates: list[str]) -> bool:
    """Check if any candidate string appears in text (case-insensitive)."""
    lower = _normalize_text(text)
    for c in candidates:
        if _normalize_text(c) in lower:
            return True
    return False


def _extract_reference_aliases(sample: EvaluationSample) -> dict[str, list[str]]:
    """Build a mapping from ref_id to its known aliases (citation, label, task label)."""
    aliases: dict[str, list[str]] = {}
    nodes = sample.subgraph.get("nodes") or []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        nid = str(node.get("id") or "").strip()
        if nid not in sample.required_reference_ids:
            continue
        alias_list: list[str] = [nid]
        attrs = node.get("attributes") or {}
        if isinstance(attrs, dict):
            citation = str(attrs.get("citation") or "").strip()
            if citation:
                alias_list.append(citation)
        label = str(node.get("label") or "").strip()
        if label:
            alias_list.append(label)
        _add_synthetic_aliases(nid, alias_list)
        aliases[nid] = alias_list
    return aliases


def _add_synthetic_aliases(node_id: str, alias_list: list[str]) -> None:
    """Add synthetic human-readable aliases for QA-local reference IDs."""
    m = re.match(r"^(image|table)_(\d+)$", node_id)
    if not m:
        return
    ref_type, number = m.group(1), m.group(2)
    if ref_type == "image":
        candidates = [f"Figure {number}", f"Fig {number}", f"Fig. {number}"]
    else:
        candidates = [f"Table {number}"]
    for c in candidates:
        if c not in alias_list:
            alias_list.append(c)


def _strip_punct(word: str) -> str:
    """Strip leading and trailing punctuation from a word."""
    return word.strip(".,;:!?\"'()[]{}<>-")


def _sentence_split(text: str) -> list[str]:
    """Split text into sentences for per-sentence matching."""
    return [s.strip() for s in re.split(r"[.。!！?\n]+", text) if s.strip()]


def _node_match_candidates(node: dict[str, Any]) -> list[str]:
    """Build preferred textual candidates for node-level coverage matching."""
    node_id = str(node.get("id") or "").strip()
    node_type = str(node.get("type") or "").strip().lower()
    candidates: list[str] = [node_id] if node_id else []

    if node_type == "evidence":
        visual = str(node.get("visual_evidence_text") or "").strip()
        if visual and visual not in candidates:
            candidates.append(visual)

    label = str(node.get("label") or "").strip()
    if label and label not in candidates:
        candidates.append(label)

    return candidates


# ---------------------------------------------------------------------------
# Deterministic Grader → RuleDiagnostics
# ---------------------------------------------------------------------------

def grade_deterministic(
    sample: EvaluationSample,
    answer_text: str,
    *,
    setting: str,
    trajectory: list[dict[str, Any]] | None = None,
    run_summary: dict[str, Any] | None = None,
    max_agent_turns: int = 12,
) -> RuleDiagnostics:
    """Run all deterministic checks on an answer.

    Returns RuleDiagnostics with pure rule-based fields.
    """
    has_final_answer = bool(str(answer_text or "").strip())
    format_valid = has_final_answer

    # Reference coverage via heuristic matching
    aliases = _extract_reference_aliases(sample)
    matched: list[str] = []
    missing: list[str] = []
    for ref_id in sample.required_reference_ids:
        candidates = aliases.get(ref_id, [ref_id])
        if _text_contains_any(answer_text, candidates):
            matched.append(ref_id)
        else:
            missing.append(ref_id)

    total = len(sample.required_reference_ids)
    required_reference_coverage = len(matched) / total if total > 0 else 1.0

    # Gate fields for capability aggregation
    has_required_intermediate_claims = len(sample.required_intermediate_claims) > 0

    # Judgeable tool actions: non-submit_final_answer actions
    has_judgeable_tool_actions = False
    if setting == "full_agent" and trajectory:
        for event in trajectory:
            if not isinstance(event, dict):
                continue
            action = event.get("action") or {}
            if not isinstance(action, dict):
                continue
            action_type = str(action.get("action_type") or "").strip().lower()
            if action_type and action_type != "submit_final_answer":
                has_judgeable_tool_actions = True
                break

    return RuleDiagnostics(
        has_final_answer=has_final_answer,
        format_valid=format_valid,
        required_reference_coverage=round(required_reference_coverage, 4),
        matched_reference_ids=matched,
        missing_reference_ids=missing,
        has_required_intermediate_claims=has_required_intermediate_claims,
        has_judgeable_tool_actions=has_judgeable_tool_actions,
    )


# ---------------------------------------------------------------------------
# Graph Grader (coverage only)
# ---------------------------------------------------------------------------

def _match_nodes_in_answer(
    answer_text: str,
    node_ids: list[str],
    subgraph: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Match node IDs against answer text using label/statement heuristics."""
    nodes = subgraph.get("nodes") or []
    node_labels: dict[str, list[str]] = {}
    for node in nodes:
        if not isinstance(node, dict):
            continue
        nid = str(node.get("id") or "").strip()
        node_labels[nid] = _node_match_candidates(node) or [nid]

    sentences = _sentence_split(answer_text)

    matched: list[str] = []
    missing: list[str] = []
    for nid in node_ids:
        candidates = node_labels.get(nid, [nid])
        is_matched = _any_label_overlaps(sentences, candidates)
        if is_matched:
            matched.append(nid)
        else:
            missing.append(nid)
    return matched, missing


def _any_label_overlaps(sentences: list[str], candidates: list[str]) -> bool:
    """Check if any candidate label has significant overlap with any sentence."""
    for candidate in candidates:
        cand = _normalize_text(candidate)
        if not cand:
            continue
        for sentence in sentences:
            sent = _normalize_text(sentence)
            if cand in sent:
                return True
            cand_words = {_strip_punct(w) for w in cand.split() if len(_strip_punct(w)) > 3}
            if not cand_words:
                continue
            sent_words = {_strip_punct(w) for w in sent.split()}
            overlap = cand_words & sent_words
            if len(overlap) >= max(2, len(cand_words) // 2 + 1):
                return True
    return False


def _compute_coverage(matched_count: int, total: int) -> float | None:
    """Compute coverage ratio. Returns None if total is 0 (not applicable)."""
    if total == 0:
        return None
    return round(matched_count / total, 4)


def grade_graph_rule_based(
    sample: EvaluationSample,
    answer_text: str,
) -> GraphJudgeResult:
    """Run graph-structure diagnostics using pure rule-based matching (fallback, coverage only)."""
    answer = str(answer_text or "")

    # Evidence coverage
    matched_evidence, missing_evidence = _match_nodes_in_answer(
        answer, sample.required_evidence_nodes, sample.subgraph
    )
    ev_total = len(sample.required_evidence_nodes)
    witness_evidence_coverage = _compute_coverage(len(matched_evidence), ev_total)

    # Intermediate claim coverage
    ic_node_ids = [ic["node_id"] for ic in sample.required_intermediate_claims]
    matched_ic, missing_ic = _match_nodes_in_answer(answer, ic_node_ids, sample.subgraph)
    ic_total = len(ic_node_ids)
    intermediate_claim_coverage = _compute_coverage(len(matched_ic), ic_total)

    return GraphJudgeResult(
        witness_evidence_coverage=witness_evidence_coverage,
        intermediate_claim_coverage=intermediate_claim_coverage,
        matched_evidence_node_ids=matched_evidence,
        missing_evidence_node_ids=missing_evidence,
        matched_intermediate_claim_node_ids=matched_ic,
        missing_intermediate_claim_node_ids=missing_ic,
    )


# ---------------------------------------------------------------------------
# LLM Graph Judge (coverage only)
# ---------------------------------------------------------------------------

def _lookup_node_detail(
    node_id: str,
    subgraph: dict[str, Any],
) -> dict[str, str]:
    """Look up a node's label and citation from the subgraph."""
    nodes = subgraph.get("nodes") or []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        if str(node.get("id") or "").strip() == node_id:
            candidates = _node_match_candidates(node)
            label = candidates[1] if len(candidates) > 1 else (candidates[0] if candidates else "")
            original_label = str(node.get("label") or "").strip()
            attrs = node.get("attributes") or {}
            citation = str(attrs.get("citation") or "").strip() if isinstance(attrs, dict) else ""
            return {"label": label, "citation": citation, "original_label": original_label}
    return {"label": "", "citation": "", "original_label": ""}


def build_graph_judge_input(
    sample: EvaluationSample,
    answer_text: str,
    *,
    matched_reference_ids: list[str] | None = None,
) -> LLMGraphJudgeInput:
    """Build the LLM graph judge input contract from a sample and answer (coverage only)."""
    evidence_nodes: list[dict[str, str]] = []
    for nid in sample.required_evidence_nodes:
        detail = _lookup_node_detail(nid, sample.subgraph)
        evidence_nodes.append({
            "node_id": nid,
            "label": detail["label"],
            "citation": detail["citation"],
            "original_label": detail["original_label"],
        })

    return LLMGraphJudgeInput(
        question=sample.question,
        answer_text=str(answer_text or ""),
        required_reference_ids=sample.required_reference_ids,
        required_evidence_nodes=evidence_nodes,
        required_intermediate_claims=sample.required_intermediate_claims,
        query_profile=sample.query_profile.to_dict(),
        deterministic_context={
            "matched_reference_ids": matched_reference_ids or [],
        },
    )


GRAPH_JUDGE_SYSTEM_PROMPT = (
    "You are a scientific QA graph-structure judge. Your task is NOT to score overall answer "
    "quality. You only judge whether the agent's answer substantively covers the specified "
    "evidence nodes and intermediate claims.\n\n"
    "RULES:\n"
    "1. You are judging structural coverage, not overall quality or correctness.\n"
    "2. Allow semantic equivalence — the answer does not need to repeat node labels verbatim. "
    "If the answer's content supports the core scientific meaning of a node, mark it as matched.\n"
    "3. A node is matched only when the answer substantively engages with its scientific point. "
    "Vague or tangential mentions do not count.\n"
    "4. Only output node IDs that appear in the input. Never invent new node IDs.\n"
    "5. Do NOT output coverage scores — only node-level yes/no judgments.\n\n"
    + _COMPACT_JSON_JUDGE_RULES
    + "OUTPUT FORMAT: You must output exactly one JSON object with this schema:\n"
    '{"evidence_node_judgments": [{"node_id": "id1", "raw_label": "yes"}, ...], '
    '"intermediate_claim_judgments": [{"node_id": "id3", "raw_label": "yes"}, ...], '
    '"judge_rationale": "<brief>"}\n\n'
    "All node IDs must only come from the input. "
    'raw_label must be "yes" or "no". '
    "Output raw JSON without markdown code fences."
)


def build_graph_judge_messages(judge_input: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the messages list for the graph judge LLM call."""
    user_content = json.dumps(judge_input, ensure_ascii=False, indent=2)
    return [
        {"role": "system", "content": GRAPH_JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def run_llm_graph_judge(
    judge_input: dict[str, Any],
    *,
    model: str,
    base_url: str,
    api_key: str = "EMPTY",
    timeout: float = 120.0,
) -> dict[str, Any] | None:
    """Call the LLM graph judge and return parsed structured output, or None on failure."""
    import httpx

    messages = build_graph_judge_messages(judge_input)
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": _GRAPH_JUDGE_MAX_TOKENS,
    }
    try:
        response = httpx.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
        record_token_usage(
            raw_usage=extract_response_token_usage(data),
            agent="evaluation.graph_judge",
            model=model,
            mode="judge",
            extra={"judge_type": "graph"},
        )
        content = str(data["choices"][0]["message"]["content"] or "").strip()
    except Exception:
        return None

    parsed = _parse_judge_output(content)
    if parsed is None:
        return None

    for field in ("evidence_node_judgments", "intermediate_claim_judgments"):
        if field not in parsed:
            return None

    return parsed


def validate_graph_judge_output(
    sample: EvaluationSample,
    judge_output: dict[str, Any],
) -> list[str]:
    """Validate the raw graph-judge node contract before aggregation."""
    if not isinstance(judge_output, dict):
        return ["output_not_object"]

    issues: list[str] = []
    expected_by_field = {
        "evidence_node_judgments": list(sample.required_evidence_nodes),
        "intermediate_claim_judgments": [
            str(claim.get("node_id") or "").strip()
            for claim in sample.required_intermediate_claims
        ],
    }
    gold_node_ids = {
        str(node.get("id") or "").strip()
        for node in sample.subgraph.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "").strip()
    }

    if "judge_rationale" not in judge_output:
        issues.append("missing_field:judge_rationale")

    for field, expected_ids in expected_by_field.items():
        judgments = judge_output.get(field)
        if not isinstance(judgments, list):
            issues.append(f"invalid_field_type:{field}")
            continue

        seen: list[str] = []
        for index, judgment in enumerate(judgments):
            if not isinstance(judgment, dict):
                issues.append(f"invalid_judgment:{field}[{index}]")
                continue
            if "node_id" not in judgment or "raw_label" not in judgment:
                issues.append(f"missing_judgment_field:{field}[{index}]")
                continue
            node_id = str(judgment.get("node_id") or "").strip()
            raw_label = str(judgment.get("raw_label") or "").strip().lower()
            seen.append(node_id)
            if node_id not in gold_node_ids:
                issues.append(f"node_not_in_gold:{field}:{node_id}")
            if node_id not in expected_ids:
                issues.append(f"unexpected_node_id:{field}:{node_id}")
            if raw_label not in {"yes", "no"}:
                issues.append(f"invalid_raw_label:{field}:{node_id}")

        duplicates = sorted({node_id for node_id in seen if seen.count(node_id) > 1})
        for node_id in duplicates:
            issues.append(f"duplicate_node_id:{field}:{node_id}")
        for node_id in expected_ids:
            if node_id not in seen:
                issues.append(f"missing_node_id:{field}:{node_id}")

    return list(dict.fromkeys(issues))


def validate_graph_judge_result(
    sample: EvaluationSample,
    graph: GraphJudgeResult | dict[str, Any],
    *,
    require_judgments: bool = True,
) -> list[str]:
    """Validate node IDs, partitions, and coverage values in a graph result."""
    payload = graph.to_dict() if isinstance(graph, GraphJudgeResult) else graph
    if not isinstance(payload, dict):
        return ["result_not_object"]

    issues: list[str] = []
    required_fields = [
        "witness_evidence_coverage",
        "intermediate_claim_coverage",
        "evidence_node_judgments",
        "intermediate_claim_judgments",
        "matched_evidence_node_ids",
        "missing_evidence_node_ids",
        "matched_intermediate_claim_node_ids",
        "missing_intermediate_claim_node_ids",
        "judge_rationale",
        "judge_metadata",
    ]
    for field in required_fields:
        if field not in payload:
            issues.append(f"missing_field:{field}")

    expected_evidence = list(sample.required_evidence_nodes)
    expected_claims = [
        str(claim.get("node_id") or "").strip()
        for claim in sample.required_intermediate_claims
    ]

    def validate_partition(
        matched_field: str,
        missing_field: str,
        expected_ids: list[str],
        coverage_field: str,
    ) -> None:
        matched = payload.get(matched_field)
        missing = payload.get(missing_field)
        if not isinstance(matched, list):
            issues.append(f"invalid_field_type:{matched_field}")
            matched = []
        if not isinstance(missing, list):
            issues.append(f"invalid_field_type:{missing_field}")
            missing = []

        for field, values in ((matched_field, matched), (missing_field, missing)):
            duplicates = sorted({node_id for node_id in values if values.count(node_id) > 1})
            for node_id in duplicates:
                issues.append(f"duplicate_node_id:{field}:{node_id}")
            for node_id in values:
                if node_id not in expected_ids:
                    issues.append(f"unexpected_node_id:{field}:{node_id}")

        overlap = sorted(set(matched) & set(missing))
        for node_id in overlap:
            issues.append(f"matched_missing_overlap:{coverage_field}:{node_id}")
        for node_id in expected_ids:
            if node_id not in set(matched) | set(missing):
                issues.append(f"unpartitioned_node_id:{coverage_field}:{node_id}")

        coverage = payload.get(coverage_field)
        if not expected_ids:
            if coverage is not None:
                issues.append(f"coverage_not_null_when_not_applicable:{coverage_field}")
            return
        if (
            not isinstance(coverage, (int, float))
            or isinstance(coverage, bool)
            or not math.isfinite(float(coverage))
            or not 0.0 <= float(coverage) <= 1.0
        ):
            issues.append(f"invalid_coverage:{coverage_field}")
            return
        expected_coverage = round(len(matched) / len(expected_ids), 4)
        if not math.isclose(float(coverage), expected_coverage, abs_tol=5e-5):
            issues.append(f"coverage_mismatch:{coverage_field}")

    validate_partition(
        "matched_evidence_node_ids",
        "missing_evidence_node_ids",
        expected_evidence,
        "witness_evidence_coverage",
    )
    validate_partition(
        "matched_intermediate_claim_node_ids",
        "missing_intermediate_claim_node_ids",
        expected_claims,
        "intermediate_claim_coverage",
    )

    if require_judgments:
        raw_payload = {
            "evidence_node_judgments": payload.get("evidence_node_judgments"),
            "intermediate_claim_judgments": payload.get("intermediate_claim_judgments"),
            "judge_rationale": payload.get("judge_rationale"),
        }
        issues.extend(validate_graph_judge_output(sample, raw_payload))

        judgment_fields = [
            (
                "evidence_node_judgments",
                "matched_evidence_node_ids",
                "missing_evidence_node_ids",
            ),
            (
                "intermediate_claim_judgments",
                "matched_intermediate_claim_node_ids",
                "missing_intermediate_claim_node_ids",
            ),
        ]
        for judgment_field, matched_field, missing_field in judgment_fields:
            judgments = payload.get(judgment_field)
            if not isinstance(judgments, list):
                continue
            yes_ids = {
                str(item.get("node_id") or "").strip()
                for item in judgments
                if isinstance(item, dict)
                and str(item.get("raw_label") or "").strip().lower() == "yes"
            }
            no_ids = {
                str(item.get("node_id") or "").strip()
                for item in judgments
                if isinstance(item, dict)
                and str(item.get("raw_label") or "").strip().lower() == "no"
            }
            if yes_ids != set(payload.get(matched_field) or []):
                issues.append(f"judgment_partition_mismatch:{matched_field}")
            if no_ids != set(payload.get(missing_field) or []):
                issues.append(f"judgment_partition_mismatch:{missing_field}")

    return list(dict.fromkeys(issues))


def _aggregate_graph_judge_output(
    sample: EvaluationSample,
    judge_output: dict[str, Any],
) -> GraphJudgeResult:
    """Aggregate LLM graph judge structured output into GraphJudgeResult (coverage only)."""
    # Evidence coverage
    ev_judgments = judge_output.get("evidence_node_judgments") or []
    if not isinstance(ev_judgments, list):
        ev_judgments = []
    ev_total = len(sample.required_evidence_nodes)
    matched_evidence = [j["node_id"] for j in ev_judgments
                        if isinstance(j, dict) and str(j.get("raw_label", "")).strip().lower() == "yes"]
    missing_evidence = [j["node_id"] for j in ev_judgments
                        if isinstance(j, dict) and str(j.get("raw_label", "")).strip().lower() == "no"]
    witness_evidence_coverage = _compute_coverage(len(matched_evidence), ev_total)

    # Intermediate claim coverage
    ic_judgments = judge_output.get("intermediate_claim_judgments") or []
    if not isinstance(ic_judgments, list):
        ic_judgments = []
    ic_total = len(sample.required_intermediate_claims)
    matched_ic = [j["node_id"] for j in ic_judgments
                  if isinstance(j, dict) and str(j.get("raw_label", "")).strip().lower() == "yes"]
    missing_ic = [j["node_id"] for j in ic_judgments
                  if isinstance(j, dict) and str(j.get("raw_label", "")).strip().lower() == "no"]
    intermediate_claim_coverage = _compute_coverage(len(matched_ic), ic_total)

    return GraphJudgeResult(
        witness_evidence_coverage=witness_evidence_coverage,
        intermediate_claim_coverage=intermediate_claim_coverage,
        evidence_node_judgments=ev_judgments,
        intermediate_claim_judgments=ic_judgments,
        matched_evidence_node_ids=matched_evidence,
        missing_evidence_node_ids=missing_evidence,
        matched_intermediate_claim_node_ids=matched_ic,
        missing_intermediate_claim_node_ids=missing_ic,
        judge_rationale=str(judge_output.get("judge_rationale", "")).strip(),
        judge_metadata={"raw_content": ""},
    )


def grade_graph_with_llm(
    sample: EvaluationSample,
    answer_text: str,
    *,
    model: str = "",
    base_url: str = "",
    api_key: str = "EMPTY",
    timeout: float = 120.0,
    matched_reference_ids: list[str] | None = None,
) -> tuple[GraphJudgeResult, list[str]]:
    """Grade graph structure using LLM node-level judgment, with rule-based fallback.

    Returns (graph_judge_result, review_flags).
    """
    review_flags: list[str] = []
    do_llm = bool(model and base_url)

    if do_llm:
        judge_output = None
        try:
            judge_input = build_graph_judge_input(
                sample, answer_text,
                matched_reference_ids=matched_reference_ids,
            )
            judge_output = run_llm_graph_judge(
                judge_input.to_dict(),
                model=model,
                base_url=base_url,
                api_key=api_key,
                timeout=timeout,
            )
            if judge_output is not None:
                output_issues = validate_graph_judge_output(sample, judge_output)
                if not output_issues:
                    graph = _aggregate_graph_judge_output(sample, judge_output)
                    result_issues = validate_graph_judge_result(sample, graph)
                    if not result_issues:
                        return graph, review_flags
                review_flags.append("graph_judge_output_invalid")
        except Exception:
            pass

        if judge_output is None:
            review_flags.append("graph_judge_call_failed")
        review_flags.append("graph_rule_fallback_used")

    graph = grade_graph_rule_based(sample, answer_text)
    return graph, review_flags


# Backward-compatible alias
grade_graph = grade_graph_rule_based


# ---------------------------------------------------------------------------
# Trajectory Grader (internal, not in main output)
# ---------------------------------------------------------------------------

def grade_trajectory(
    trajectory: list[dict[str, Any]] | None,
) -> TrajectoryDiagnostics:
    """Extract trajectory diagnostics from trajectory.jsonl rows."""
    if not trajectory:
        return TrajectoryDiagnostics(
            trajectory_event_count=0,
            search_count=0,
            fetch_count=0,
            image_observation_count=0,
            redundant_action_ratio=0.0,
        )

    search_count = 0
    fetch_count = 0
    crop_count = 0
    total = len(trajectory)

    search_queries: list[str] = []
    fetch_urls: list[str] = []
    crop_bboxes: list[list[float]] = []

    for row in trajectory:
        if not isinstance(row, dict):
            continue
        action = row.get("action") or {}
        if not isinstance(action, dict):
            continue
        action_type = str(action.get("action_type") or "").strip().lower()

        if action_type == "search":
            search_count += 1
            query = str(action.get("query") or "").strip()
            search_queries.append(query)
        elif action_type == "fetch_page":
            fetch_count += 1
            url = str(action.get("url") or "").strip()
            fetch_urls.append(url)
        elif action_type == "crop_image":
            crop_count += 1
            bbox = action.get("bbox") or []
            if (
                isinstance(bbox, (list, tuple))
                and len(bbox) >= 4
                and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in bbox[:4])
            ):
                crop_bboxes.append([float(value) for value in bbox[:4]])

    # Redundant action detection
    redundant = 0
    seen_queries: set[str] = set()
    for q in search_queries:
        normalized = _normalize_text(q)
        if normalized in seen_queries:
            redundant += 1
        seen_queries.add(normalized)

    seen_urls: set[str] = set()
    for u in fetch_urls:
        normalized = _normalize_text(u)
        if normalized in seen_urls:
            redundant += 1
        seen_urls.add(normalized)

    for i in range(len(crop_bboxes)):
        for j in range(i + 1, len(crop_bboxes)):
            if _bbox_iou(crop_bboxes[i], crop_bboxes[j]) > 0.7:
                redundant += 1

    redundant_action_ratio = round(redundant / total, 4) if total > 0 else 0.0

    action_usefulness_ratio = _compute_action_usefulness(
        search_count=search_count,
        fetch_count=fetch_count,
        crop_count=crop_count,
        total=total,
    )

    return TrajectoryDiagnostics(
        trajectory_event_count=total,
        search_count=search_count,
        fetch_count=fetch_count,
        image_observation_count=crop_count,
        redundant_action_ratio=redundant_action_ratio,
        action_usefulness_ratio=action_usefulness_ratio,
    )


def _compute_action_usefulness(
    *,
    search_count: int,
    fetch_count: int,
    crop_count: int,
    total: int,
) -> float | None:
    """First-pass lightweight action usefulness proxy."""
    if total == 0:
        return None
    active_actions = search_count + fetch_count + crop_count
    if active_actions == 0:
        return None
    ratio = active_actions / total
    base = 0.7 if ratio >= 0.5 else 0.5
    if total > 5:
        base = max(0.3, base - 0.05 * (total - 5))
    return round(base, 4)


def _bbox_iou(a: list[float], b: list[float]) -> float:
    """Compute IoU for two normalized bboxes [x1, y1, x2, y2]."""
    if len(a) < 4 or len(b) < 4:
        return 0.0
    x_left = max(a[0], b[0])
    y_top = max(a[1], b[1])
    x_right = min(a[2], b[2])
    y_bottom = min(a[3], b[3])
    if x_right <= x_left or y_bottom <= y_top:
        return 0.0
    intersection = (x_right - x_left) * (y_bottom - y_top)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# JSON parse helper
# ---------------------------------------------------------------------------

def _parse_judge_output(content: str) -> dict[str, Any] | None:
    """Parse JSON from a judge response, handling markdown fences."""
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    candidates = [text]
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        inner = text[start:end + 1].strip()
        if inner and inner != text:
            candidates.append(inner)

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


# ---------------------------------------------------------------------------
# Raw label → numeric conversion
# ---------------------------------------------------------------------------

def _raw_label_to_numeric(raw_label: str, item_type: str) -> float | None:
    """Convert a raw_label to numeric score. Returns None for 'null'."""
    label = str(raw_label or "").strip().lower()
    if label == "null":
        return None
    if item_type == "binary":
        if label == "yes":
            return 1.0
        if label == "no":
            return 0.0
        return None
    # ternary
    if label in ("yes", "strong"):
        return 1.0
    elif label in ("partial", "weak"):
        return 0.5
    elif label == "no":
        return 0.0
    return None


# ---------------------------------------------------------------------------
# Generic axis item aggregation
# ---------------------------------------------------------------------------

def _aggregate_axis_score(
    items_def: list[tuple[str, str]],
    item_scores: dict[str, dict[str, Any]],
    *,
    gate_item: tuple[str, str] | None = None,
) -> float | None:
    """Aggregate sub-item scores into axis score via mean of applicable items.

    Args:
        items_def: List of (item_key, item_type) tuples.
        item_scores: Dict of item_key → {"raw_label": str, ...}.
        gate_item: Optional (item_key, expected_label) for exploration gate.
    """
    # Gate check: if gate specified and gate item is "no" → score = 0
    if gate_item is not None:
        gate_key, gate_type = gate_item
        gate_entry = item_scores.get(gate_key, {})
        gate_label = _extract_axis_item_raw_label(gate_entry)
        if gate_label == "no":
            return 0.0
        gate_score = _extract_axis_item_numeric_score(gate_entry, gate_type)
        if gate_score == 0.0:
            return 0.0

    numeric_scores: list[float] = []
    for item_key, item_type in items_def:
        entry = item_scores.get(item_key, {})
        score = _extract_axis_item_numeric_score(entry, item_type)
        if score is not None:
            numeric_scores.append(score)

    if not numeric_scores:
        return None
    return round(sum(numeric_scores) / len(numeric_scores), 4)


def _enrich_item_scores(
    raw_items: dict[str, Any],
    items_def: list[tuple[str, str]],
) -> dict[str, Any]:
    """Enrich raw item labels with numeric_score."""
    enriched: dict[str, Any] = {}
    for item_key, item_type in items_def:
        entry = raw_items.get(item_key, {})
        raw_label = _extract_axis_item_raw_label(entry)
        numeric = _extract_axis_item_numeric_score(entry, item_type)
        enriched[item_key] = {
            "raw_label": raw_label,
            "numeric_score": numeric,
        }
    return enriched


def _extract_axis_item_raw_label(entry: Any) -> str:
    """Return normalized raw_label when present; numeric-only fallbacks keep an empty label."""
    if not isinstance(entry, dict):
        return ""
    return str(entry.get("raw_label", "")).strip().lower()


def _extract_axis_item_numeric_score(entry: Any, item_type: str) -> float | None:
    """Accept schema-correct labels first, then tolerate numeric fallbacks in [0, 1]."""
    raw_label = _extract_axis_item_raw_label(entry)
    score = _raw_label_to_numeric(raw_label, item_type)
    if score is not None:
        return score
    if isinstance(entry, dict):
        return _coerce_axis_numeric_fallback(entry.get("numeric_score"))
    return _coerce_axis_numeric_fallback(entry)


def _coerce_axis_numeric_fallback(value: Any) -> float | None:
    """Coerce numeric fallback values from judge outputs while rejecting invalid ranges."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if math.isnan(numeric) or math.isinf(numeric):
        return None
    if numeric < 0.0 or numeric > 1.0:
        return None
    return round(numeric, 4)


# ---------------------------------------------------------------------------
# Axis judge generic caller
# ---------------------------------------------------------------------------

def _run_axis_judge(
    *,
    judge_input: dict[str, Any],
    system_prompt: str,
    model: str,
    base_url: str,
    api_key: str,
    timeout: float,
    judge_phase: str,
    items_def: list[tuple[str, str]],
    axis_name: str,
    gate_item: tuple[str, str] | None = None,
) -> AxisJudgeResult | None:
    """Generic axis judge caller: prompt → LLM → parse → aggregate."""
    import httpx

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(judge_input, ensure_ascii=False, indent=2)},
    ]
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": _AXIS_JUDGE_MAX_TOKENS,
    }
    try:
        response = httpx.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
        record_token_usage(
            raw_usage=extract_response_token_usage(data),
            agent=f"evaluation.{judge_phase}",
            model=model,
            mode="judge",
            extra={"judge_type": judge_phase},
        )
        content = str(data["choices"][0]["message"]["content"] or "").strip()
    except Exception:
        return None

    parsed = _parse_judge_output(content)
    if parsed is None:
        return None

    item_scores_raw = parsed.get("item_scores") or {}
    if not isinstance(item_scores_raw, dict):
        return None

    enriched = _enrich_item_scores(item_scores_raw, items_def)
    axis_score = _aggregate_axis_score(items_def, item_scores_raw, gate_item=gate_item)

    return AxisJudgeResult(
        axis_name=axis_name,
        axis_score=axis_score,
        item_scores=enriched,
        judge_rationale=str(parsed.get("judge_rationale", "")).strip(),
        judge_metadata={"model": model, "raw_content": content},
    )


# ---------------------------------------------------------------------------
# Correctness Judge
# ---------------------------------------------------------------------------

CORRECTNESS_JUDGE_SYSTEM_PROMPT = (
    "You are a scientific QA correctness judge. Your ONLY task is to judge whether the "
    "agent's final answer is semantically correct compared to the gold standard answer.\n\n"
    "CRITICAL: The agent does NOT need to explicitly state evidence, intermediate claims, "
    "or reasoning steps. As long as the final conclusion is semantically correct, the "
    "answer is correct.\n"
    "The gold standard answer is the canonical reference and may be more specific than a "
    "compressed final claim, so compare against what the standard answer actually says.\n\n"
    "Judge these sub-items (binary: yes/no/null):\n\n"
    "1. gives_final_conclusion_to_question (binary): Does the answer explicitly give a "
    "final conclusion that addresses the main question?\n"
    "2. matches_gold_final_claim (binary, legacy key name): Is the final conclusion "
    "semantically consistent with the gold standard answer?\n"
    "3. preserves_direction_polarity_comparison (binary): When the gold standard answer contains "
    "direction/polarity/comparison, does the answer preserve it? Use null if the gold "
    "standard answer does not involve direction/polarity/comparison.\n"
    "4. does_not_make_materially_conflicting_conclusion (binary): Does the answer NOT "
    "make any conclusion that materially conflicts with the gold standard answer?\n\n"
    "Scoring: binary: \"yes\"=1.0, \"no\"=0.0, \"null\"=not applicable.\n\n"
    + _COMPACT_JSON_JUDGE_RULES
    + "OUTPUT FORMAT:\n"
    '{"item_scores": {"gives_final_conclusion_to_question": {"raw_label": "yes"}, '
    '"matches_gold_final_claim": {"raw_label": "yes"}, '
    '"preserves_direction_polarity_comparison": {"raw_label": "yes"}, '
    '"does_not_make_materially_conflicting_conclusion": {"raw_label": "yes"}}, '
    '"judge_rationale": "<brief>"}\n\n'
    "Output raw JSON without markdown code fences."
)

CORRECTNESS_ITEMS: list[tuple[str, str]] = [
    ("gives_final_conclusion_to_question", "binary"),
    ("matches_gold_final_claim", "binary"),
    ("preserves_direction_polarity_comparison", "binary"),
    ("does_not_make_materially_conflicting_conclusion", "binary"),
]


def build_correctness_judge_input(
    sample: EvaluationSample,
    answer_text: str,
) -> tuple[str, dict[str, Any]]:
    """Build correctness judge input. Returns (status, judge_input_dict)."""
    sample_ok = bool(sample.question and sample.standard_answer)
    answer_ok = bool(str(answer_text or "").strip())
    if not sample_ok or not answer_ok:
        return "not_run", {}

    return "ready", {
        "question": sample.question,
        "gold_standard_answer": sample.standard_answer,
        "answer_text": str(answer_text or ""),
    }


def run_correctness_judge(
    judge_input: dict[str, Any],
    *,
    model: str,
    base_url: str,
    api_key: str = "EMPTY",
    timeout: float = 120.0,
) -> CorrectnessJudgeResult | None:
    """Call the LLM correctness judge, or None on failure."""
    import httpx

    messages = [
        {"role": "system", "content": CORRECTNESS_JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(judge_input, ensure_ascii=False, indent=2)},
    ]
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": _CORRECTNESS_JUDGE_MAX_TOKENS,
    }
    try:
        response = httpx.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
        record_token_usage(
            raw_usage=extract_response_token_usage(data),
            agent="evaluation.correctness_judge",
            model=model,
            mode="judge",
            extra={"judge_type": "correctness"},
        )
        content = str(data["choices"][0]["message"]["content"] or "").strip()
    except Exception:
        return None

    parsed = _parse_judge_output(content)
    if parsed is None:
        return None

    item_scores_raw = parsed.get("item_scores") or {}
    if not isinstance(item_scores_raw, dict):
        return None

    enriched = _enrich_item_scores(item_scores_raw, CORRECTNESS_ITEMS)
    final_claim_correct = _compute_final_claim_correct(item_scores_raw)

    return CorrectnessJudgeResult(
        final_claim_correct=final_claim_correct,
        item_scores=enriched,
        judge_rationale=str(parsed.get("judge_rationale", "")).strip(),
        judge_metadata={"model": model, "raw_content": content},
    )


def _compute_final_claim_correct(item_scores_raw: dict[str, Any]) -> bool | None:
    """Compute final_claim_correct from sub-item judgments.

    true when ALL applicable items are yes. false when ANY applicable item is no.
    null when no items are applicable.
    """
    all_yes = True
    any_applicable = False
    for item_key, _item_type in CORRECTNESS_ITEMS:
        entry = item_scores_raw.get(item_key, {})
        if not isinstance(entry, dict):
            continue
        raw_label = str(entry.get("raw_label", "")).strip().lower()
        if raw_label == "null":
            continue
        any_applicable = True
        if raw_label != "yes":
            all_yes = False
    if not any_applicable:
        return None
    return all_yes


# ---------------------------------------------------------------------------
# Requirement Judge (explicit_requirements axis)
# ---------------------------------------------------------------------------

REQUIREMENT_ITEMS: list[tuple[str, str]] = [
    ("answers_main_question", "binary"),
    ("covers_requested_joint_reading_or_comparison", "binary"),
    ("states_requested_overall_takeaway", "binary"),
    ("addresses_key_requested_dimension", "ternary"),
    ("includes_question_required_condition_or_scope", "binary"),
]

REQUIREMENT_JUDGE_SYSTEM_PROMPT = (
    "You are a scientific QA evaluator. Judge whether the answer fulfills the question's "
    "EXPLICIT requirements.\n\n"
    "Judge these sub-items:\n\n"
    "1. answers_main_question (binary): Did the answer directly address the main question?\n"
    "2. covers_requested_joint_reading_or_comparison (binary): If the question asked to "
    "combine/compare multiple figures/tables, did the answer actually do joint reading? "
    "Use null if the question does NOT require cross-figure comparison.\n"
    "3. states_requested_overall_takeaway (binary): Did the answer give the requested "
    "overall picture/conclusion/implication? Use null if the question did not request one.\n"
    "4. addresses_key_requested_dimension (ternary): Did the answer cover key dimensions "
    "the question specifically named (e.g. mechanism, comparison target, factors)?\n"
    "5. includes_question_required_condition_or_scope (binary): Did the answer stay within "
    "the required condition/scope, not drifting to wrong objects/conditions/subsets?\n\n"
    "Scoring: binary: yes=1.0, no=0.0, null=N/A. ternary: yes=1.0, partial=0.5, no=0.0, null=N/A.\n\n"
    + _COMPACT_JSON_JUDGE_RULES
    + "OUTPUT FORMAT:\n"
    '{"item_scores": {"answers_main_question": {"raw_label": "yes"}, ...}, '
    '"judge_rationale": "<brief>"}\n\n'
    "Output raw JSON without markdown code fences."
)


def build_requirement_hints(sample: EvaluationSample) -> dict[str, Any]:
    """Build rule-based hints for the requirement judge."""
    question = _normalize_text(sample.question)
    hints: dict[str, Any] = {}

    # Joint reading / comparison detection
    joint_keywords = ["compare", "comparison", "both", "across", "between", "versus", "vs", "joint", "together", "combine", "contrast", "difference", "relative"]
    hints["requires_joint_reading_or_comparison"] = any(kw in question for kw in joint_keywords)

    # Overall takeaway detection
    takeaway_keywords = ["overall", "conclusion", "takeaway", "implication", "summary", "main finding", "primary", "key insight"]
    hints["requires_overall_takeaway"] = any(kw in question for kw in takeaway_keywords)

    # Requested dimensions
    dim_keywords = ["mechanism", "why", "how", "factor", "cause", "reason", "limitation", "difference", "trend", "pattern", "relationship", "effect", "impact", "role"]
    requested_dimensions: list[str] = []
    for kw in dim_keywords:
        if kw in question:
            requested_dimensions.append(kw)
    hints["requested_dimensions"] = requested_dimensions

    # Condition / scope detection
    scope_keywords = ["under", "when", "if", "assuming", "in the context of", "for the case", "given"]
    hints["requires_condition_scope"] = any(kw in question for kw in scope_keywords)

    return hints


def build_requirement_judge_input(
    sample: EvaluationSample,
    answer_text: str,
) -> tuple[str, dict[str, Any]]:
    """Build requirement judge input. Returns (status, judge_input_dict)."""
    answer_ok = bool(str(answer_text or "").strip())
    if not answer_ok:
        return "not_run", {}

    hints = build_requirement_hints(sample)
    return "ready", {
        "question": sample.question,
        "answer_text": str(answer_text or ""),
        "query_profile": sample.query_profile.to_dict(),
        "hints": hints,
    }


# ---------------------------------------------------------------------------
# Reasoning Judge (synthesis_of_information axis)
# ---------------------------------------------------------------------------

REASONING_ITEMS: list[tuple[str, str]] = [
    ("combines_multiple_required_evidence_points", "ternary"),
    ("explains_relation_between_evidence_points", "ternary"),
    ("integrates_evidence_into_one_coherent_conclusion", "ternary"),
    ("handles_required_tradeoff_or_qualification", "ternary"),
    ("uses_intermediate_reasoning_when_needed", "ternary"),
    ("avoids_non_sequitur_or_disconnected_inference", "ternary"),
]

REASONING_JUDGE_SYSTEM_PROMPT = (
    "You are a scientific QA evaluator. Judge whether the answer synthesizes information "
    "into effective reasoning (not just listing facts).\n\n"
    "Judge these sub-items:\n\n"
    "1. combines_multiple_required_evidence_points (ternary): Did it truly use multiple "
    "evidence points together, not just mention them separately?\n"
    "2. explains_relation_between_evidence_points (ternary): Did it explain relations "
    "between evidence points, not just list them?\n"
    "3. integrates_evidence_into_one_coherent_conclusion (ternary): Did it converge "
    "multiple evidence into one coherent conclusion?\n"
    "4. handles_required_tradeoff_or_qualification (ternary): If tradeoffs/limitations "
    "exist in the evidence, did the answer handle them? Use null if no tradeoffs evident.\n"
    "5. uses_intermediate_reasoning_when_needed (ternary): Did the answer do necessary "
    "bridging reasoning steps, not just jump from observation to conclusion?\n"
    "6. avoids_non_sequitur_or_disconnected_inference (ternary): Did it avoid drawing "
    "conclusions that don't logically follow from the evidence?\n\n"
    "Scoring: ternary: yes=1.0, partial=0.5, no=0.0, null=N/A.\n\n"
    + _COMPACT_JSON_JUDGE_RULES
    + "OUTPUT FORMAT:\n"
    '{"item_scores": {"combines_multiple_required_evidence_points": {"raw_label": "yes"}, ...}, '
    '"judge_rationale": "<brief>"}\n\n'
    "Output raw JSON without markdown code fences."
)


def build_reasoning_hints(sample: EvaluationSample) -> dict[str, Any]:
    """Build rule-based hints for the reasoning judge."""
    return {
        "required_evidence_count": len(sample.required_evidence_nodes),
        "has_required_intermediate_claims": len(sample.required_intermediate_claims) > 0,
        "requires_multi_evidence_synthesis": len(sample.required_evidence_nodes) > 1,
        "requires_tradeoff_or_qualification": bool(sample.missing_knowledge_units),
    }


def build_reasoning_judge_input(
    sample: EvaluationSample,
    answer_text: str,
) -> tuple[str, dict[str, Any]]:
    """Build reasoning judge input. Returns (status, judge_input_dict)."""
    answer_ok = bool(str(answer_text or "").strip())
    if not answer_ok:
        return "not_run", {}

    hints = build_reasoning_hints(sample)
    return "ready", {
        "question": sample.question,
        "answer_text": str(answer_text or ""),
        "query_profile": sample.query_profile.to_dict(),
        "hints": hints,
    }


# ---------------------------------------------------------------------------
# Communication Judge (communication_quality axis)
# ---------------------------------------------------------------------------

COMMUNICATION_ITEMS: list[tuple[str, str]] = [
    ("has_clear_structure_and_progression", "ternary"),
    ("uses_scientifically_precise_language", "ternary"),
    ("is_internally_consistent", "binary"),
    ("is_concise_without_losing_core_content", "ternary"),
    ("distinguishes_observation_vs_interpretation_clearly", "ternary"),
]

COMMUNICATION_JUDGE_SYSTEM_PROMPT = (
    "You are a scientific QA evaluator. Judge the communication quality of the answer.\n\n"
    "Judge these sub-items:\n\n"
    "1. has_clear_structure_and_progression (ternary): Clear structure from observation "
    "to explanation to conclusion?\n"
    "2. uses_scientifically_precise_language (ternary): Scientifically accurate terminology, "
    "avoiding vague filler?\n"
    "3. is_internally_consistent (binary): Is the answer free of self-contradiction?\n"
    "4. is_concise_without_losing_core_content (ternary): Concise while keeping core content?\n"
    "5. distinguishes_observation_vs_interpretation_clearly (ternary): Does it separate "
    "what is directly observed from interpretation?\n\n"
    "Scoring: binary: yes=1.0, no=0.0, null=N/A. ternary: yes=1.0, partial=0.5, no=0.0, null=N/A.\n\n"
    + _COMPACT_JSON_JUDGE_RULES
    + "OUTPUT FORMAT:\n"
    '{"item_scores": {"has_clear_structure_and_progression": {"raw_label": "yes"}, ...}, '
    '"judge_rationale": "<brief>"}\n\n'
    "Output raw JSON without markdown code fences."
)


def build_communication_judge_input(
    sample: EvaluationSample,
    answer_text: str,
) -> tuple[str, dict[str, Any]]:
    """Build communication judge input. Returns (status, judge_input_dict)."""
    answer_ok = bool(str(answer_text or "").strip())
    if not answer_ok:
        return "not_run", {}

    return "ready", {
        "question": sample.question,
        "answer_text": str(answer_text or ""),
        "query_profile": sample.query_profile.to_dict(),
        "hints": {},
    }


# ---------------------------------------------------------------------------
# Instruction Judge (instruction_following axis)
# ---------------------------------------------------------------------------

INSTRUCTION_ITEMS: list[tuple[str, str]] = [
    ("stays_on_scope", "binary"),
    ("does_not_present_speculation_as_fact", "ternary"),
    ("follows_requested_answer_style_or_constraint", "ternary"),
    ("does_not_ignore_explicit_task_constraints", "binary"),
]

INSTRUCTION_JUDGE_SYSTEM_PROMPT = (
    "You are a scientific QA evaluator. Judge whether the answer follows task boundaries "
    "and explicit constraints.\n\n"
    "Judge these sub-items:\n\n"
    "1. stays_on_scope (binary): No serious off-topic drift?\n"
    "2. does_not_present_speculation_as_fact (ternary): Avoids presenting uncertain "
    "inference as established fact?\n"
    "3. follows_requested_answer_style_or_constraint (ternary): Conforms to requested "
    "answer style, comparison method, scope?\n"
    "4. does_not_ignore_explicit_task_constraints (binary): No violation of explicit "
    "constraints (must cite, must compare, etc.)?\n\n"
    "Scoring: binary: yes=1.0, no=0.0, null=N/A. ternary: yes=1.0, partial=0.5, no=0.0, null=N/A.\n\n"
    + _COMPACT_JSON_JUDGE_RULES
    + "OUTPUT FORMAT:\n"
    '{"item_scores": {"stays_on_scope": {"raw_label": "yes"}, ...}, '
    '"judge_rationale": "<brief>"}\n\n'
    "Output raw JSON without markdown code fences."
)


def build_instruction_hints(sample: EvaluationSample) -> dict[str, Any]:
    """Build rule-based hints for the instruction judge."""
    question = _normalize_text(sample.question)
    hints: dict[str, Any] = {}

    # Explicit constraints
    constraint_keywords = ["must", "should", "required", "only use", "based solely", "cite", "reference",
                          "compare", "list", "describe", "explain", "analyze", "summarize"]
    explicit_constraints = [kw for kw in constraint_keywords if kw in question]
    hints["explicit_constraints"] = explicit_constraints

    # Answer style
    style_map = {
        "compare": "comparison",
        "contrast": "comparison",
        "versus": "comparison",
        "vs": "comparison",
        "describe": "descriptive",
        "explain": "explanatory",
        "list": "list",
        "analyze": "analytical",
        "summarize": "summary",
    }
    for kw, style in style_map.items():
        if kw in question:
            hints["requested_answer_style"] = style
            break
    else:
        hints["requested_answer_style"] = "general"

    # Scope anchor
    hints["scope_anchor"] = sample.question[:200] if sample.question else ""

    return hints


def build_instruction_judge_input(
    sample: EvaluationSample,
    answer_text: str,
) -> tuple[str, dict[str, Any]]:
    """Build instruction judge input. Returns (status, judge_input_dict)."""
    answer_ok = bool(str(answer_text or "").strip())
    if not answer_ok:
        return "not_run", {}

    hints = build_instruction_hints(sample)
    return "ready", {
        "question": sample.question,
        "answer_text": str(answer_text or ""),
        "query_profile": sample.query_profile.to_dict(),
        "hints": hints,
    }


# ---------------------------------------------------------------------------
# Exploration Judge (extra_exploration_quality axis)
# ---------------------------------------------------------------------------

EXPLORATION_ITEMS: list[tuple[str, str]] = [
    ("adds_nontrivial_extension_beyond_direct_answer", "binary"),
    ("extension_targets_relevant_scientific_question", "ternary"),
    ("extension_is_supported_or_explicitly_qualified", "ternary"),
    ("extension_adds_interpretive_value", "ternary"),
    ("extension_identifies_limitation_or_alternative_or_open_question", "ternary"),
    ("extension_suggests_useful_followup_action_or_experiment", "ternary"),
]

EXPLORATION_GATE: tuple[str, str] = ("adds_nontrivial_extension_beyond_direct_answer", "binary")

EXPLORATION_JUDGE_SYSTEM_PROMPT = (
    "You are a scientific QA evaluator. Judge the quality of any exploration beyond the "
    "direct answer to the question.\n\n"
    "IMPORTANT: If the answer has NO extra exploration beyond directly answering the "
    "question, set adds_nontrivial_extension_beyond_direct_answer to \"no\", and set ALL "
    "other sub-items to \"null\".\n\n"
    "Judge these sub-items:\n\n"
    "1. adds_nontrivial_extension_beyond_direct_answer (binary): Genuinely goes beyond "
    "the direct answer? This is the gate — if \"no\", all other items must be \"null\".\n"
    "2. extension_targets_relevant_scientific_question (ternary): Does the extension "
    "address a relevant scientific question?\n"
    "3. extension_is_supported_or_explicitly_qualified (ternary): Is the extension "
    "supported or clearly qualified as possibility/hypothesis?\n"
    "4. extension_adds_interpretive_value (ternary): Does it help understand results, "
    "mechanisms, limitations, or implications?\n"
    "5. extension_identifies_limitation_or_alternative_or_open_question (ternary): "
    "Identifies limitations, alternatives, or open questions?\n"
    "6. extension_suggests_useful_followup_action_or_experiment (ternary): "
    "Suggests useful follow-up actions or experiments?\n\n"
    "Scoring: binary: yes=1.0, no=0.0, null=N/A. ternary: yes=1.0, partial=0.5, no=0.0, null=N/A.\n\n"
    + _COMPACT_JSON_JUDGE_RULES
    + "OUTPUT FORMAT:\n"
    '{"item_scores": {"adds_nontrivial_extension_beyond_direct_answer": {"raw_label": "no"}, '
    '"extension_targets_relevant_scientific_question": {"raw_label": "null"}, ...}, '
    '"judge_rationale": "<brief>"}\n\n'
    "Output raw JSON without markdown code fences."
)


def build_exploration_judge_input(
    sample: EvaluationSample,
    answer_text: str,
) -> tuple[str, dict[str, Any]]:
    """Build exploration judge input. Returns (status, judge_input_dict)."""
    answer_ok = bool(str(answer_text or "").strip())
    if not answer_ok:
        return "not_run", {}

    return "ready", {
        "question": sample.question,
        "answer_text": str(answer_text or ""),
        "query_profile": sample.query_profile.to_dict(),
        "hints": {},
    }


# ---------------------------------------------------------------------------
# Tool-Use Judge — per-step usefulness
# ---------------------------------------------------------------------------

TOOL_USE_JUDGE_SYSTEM_PROMPT = (
    "You are a scientific agent tool-use evaluator. Your task is to judge the usefulness "
    "of each tool action step the agent took.\n\n"
    "You will be given the question, query profile, agent's final answer, and a list of "
    "judgeable tool actions. For each action, rate these sub-items:\n\n"
    "1. closes_real_evidence_gap (ternary): Did this action address a genuine evidence gap "
    "rather than being random exploration?\n"
    "2. action_type_is_appropriate_for_gap (binary): Was the action type (search/fetch/crop) "
    "appropriate for the gap?\n"
    "3. non_redundant (binary): Was this action NOT clearly redundant with prior actions?\n"
    "4. later_used_in_reasoning_or_answer (ternary): Did the agent actually use the "
    "information from this step in subsequent reasoning or the final answer?\n\n"
    "Scoring scale:\n"
    '- Binary: "yes"=1.0, "no"=0.0, "null"=not applicable\n'
    '- Ternary: "yes"=1.0, "partial"=0.5, "no"=0.0, "null"=not applicable\n\n'
    + _COMPACT_JSON_JUDGE_RULES
    + "OUTPUT FORMAT:\n"
    '{"judged_steps": [{"step_index": 0, "closes_real_evidence_gap": {"raw_label": "yes"}, '
    '"action_type_is_appropriate_for_gap": {"raw_label": "yes"}, '
    '"non_redundant": {"raw_label": "yes"}, '
    '"later_used_in_reasoning_or_answer": {"raw_label": "partial"}}], '
    '"judge_rationale": "<brief>"}\n\n'
    "Output raw JSON without markdown code fences."
)

TOOL_USE_ITEM_TYPES = {
    "closes_real_evidence_gap": "ternary",
    "action_type_is_appropriate_for_gap": "binary",
    "non_redundant": "binary",
    "later_used_in_reasoning_or_answer": "ternary",
}


def _extract_judgeable_actions(
    trajectory: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract non-submit_final_answer actions for tool-use judging."""
    judgeable: list[dict[str, Any]] = []
    for i, event in enumerate(trajectory):
        if not isinstance(event, dict):
            continue
        action = event.get("action") or {}
        if not isinstance(action, dict):
            continue
        action_type = str(action.get("action_type") or "").strip().lower()
        if action_type and action_type != "submit_final_answer":
            entry = deepcopy(action)
            entry["step_index"] = i
            entry["turn_index"] = event.get("turn_index", i)
            judgeable.append(entry)
    return judgeable


def build_tool_use_judge_input(
    sample: EvaluationSample,
    answer_text: str,
    *,
    trajectory: list[dict[str, Any]],
) -> LLMToolUseJudgeInput | None:
    """Build tool-use judge input, or None if no judgeable actions."""
    judgeable = _extract_judgeable_actions(trajectory)
    if not judgeable:
        return None

    return LLMToolUseJudgeInput(
        question=sample.question,
        query_profile=sample.query_profile.to_dict(),
        agent_final_answer=str(answer_text or ""),
        judgeable_actions=judgeable,
    )


def build_tool_use_judge_messages(judge_input: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the messages list for the tool-use judge LLM call."""
    user_content = json.dumps(judge_input, ensure_ascii=False, indent=2)
    return [
        {"role": "system", "content": TOOL_USE_JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def run_llm_tool_use_judge(
    judge_input: dict[str, Any],
    *,
    model: str,
    base_url: str,
    api_key: str = "EMPTY",
    timeout: float = 120.0,
) -> dict[str, Any] | None:
    """Call the LLM tool-use judge, or None on failure."""
    import httpx

    messages = build_tool_use_judge_messages(judge_input)
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": _TOOL_USE_JUDGE_MAX_TOKENS,
    }
    try:
        response = httpx.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        response.raise_for_status()
        data = response.json()
        record_token_usage(
            raw_usage=extract_response_token_usage(data),
            agent="evaluation.tool_use_judge",
            model=model,
            mode="judge",
            extra={"judge_type": "tool_use"},
        )
        content = str(data["choices"][0]["message"]["content"] or "").strip()
    except Exception:
        return None

    return _parse_judge_output(content)


def _aggregate_tool_use_judge_output(
    judge_output: dict[str, Any],
    judgeable_count: int,
) -> ToolUseJudgeResult:
    """Aggregate tool-use judge output into ToolUseJudgeResult."""
    judged_steps_raw = judge_output.get("judged_steps") or []
    if not isinstance(judged_steps_raw, list):
        judged_steps_raw = []

    judged_steps: list[dict[str, Any]] = []
    useful_score_sum = 0.0

    for raw_step in judged_steps_raw:
        if not isinstance(raw_step, dict):
            continue
        step_items: dict[str, Any] = {}
        step_scores: list[float] = []

        for item_key, item_type in TOOL_USE_ITEM_TYPES.items():
            entry = raw_step.get(item_key, {})
            if not isinstance(entry, dict):
                entry = {}
            raw_label = str(entry.get("raw_label", "")).strip().lower()
            numeric = _raw_label_to_numeric(raw_label, item_type)
            step_items[item_key] = {
                "raw_label": raw_label,
                "numeric_score": numeric,
            }
            if numeric is not None:
                step_scores.append(numeric)

        step_usefulness = round(sum(step_scores) / len(step_scores), 4) if step_scores else 0.0
        useful_score_sum += step_usefulness

        judged_steps.append({
            "step_index": raw_step.get("step_index"),
            "item_scores": step_items,
            "step_usefulness_score": step_usefulness,
        })

    judged_count = len(judged_steps)
    tool_use_quality: float | None
    if judged_count > 0:
        tool_use_quality = round(useful_score_sum / judged_count, 4)
    else:
        tool_use_quality = None

    return ToolUseJudgeResult(
        judged_steps=judged_steps,
        judged_tool_action_count=judged_count,
        useful_score_sum=round(useful_score_sum, 4),
        tool_use_quality=tool_use_quality,
        judge_rationale=str(judge_output.get("judge_rationale", "")).strip(),
        judge_metadata={},
    )


def grade_tool_use_with_llm(
    sample: EvaluationSample,
    answer_text: str,
    *,
    trajectory: list[dict[str, Any]],
    model: str = "",
    base_url: str = "",
    api_key: str = "EMPTY",
    timeout: float = 120.0,
) -> ToolUseJudgeResult | None:
    """Grade tool-use via LLM per-step judgment. Returns None if no judgeable actions."""
    judge_input = build_tool_use_judge_input(
        sample, answer_text, trajectory=trajectory,
    )
    if judge_input is None:
        return None

    do_llm = bool(model and base_url)
    if not do_llm:
        return None

    judgeable = _extract_judgeable_actions(trajectory)
    judge_output = run_llm_tool_use_judge(
        judge_input.to_dict(),
        model=model,
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
    )

    if judge_output is None:
        return None

    return _aggregate_tool_use_judge_output(judge_output, len(judgeable))


# ---------------------------------------------------------------------------
# Use of references derivation
# ---------------------------------------------------------------------------

def _compute_use_of_references(
    *,
    required_evidence_nodes: list[str],
    required_reference_ids: list[str],
    witness_evidence_coverage: float | None,
    required_reference_coverage: float,
) -> float | None:
    """Code-derived use_of_references axis.

    1. If required_evidence_nodes non-empty: use_of_references = witness_evidence_coverage
    2. Else if required_reference_ids non-empty: use_of_references = required_reference_coverage
    3. Else: null
    """
    if required_evidence_nodes:
        return witness_evidence_coverage
    if required_reference_ids:
        return required_reference_coverage
    return None


# ---------------------------------------------------------------------------
# Failure mode detection
# ---------------------------------------------------------------------------

def detect_failure_modes(
    rule: RuleDiagnostics,
    graph: GraphJudgeResult,
    *,
    is_correct: bool | None = None,
    setting: str = "",
) -> list[str]:
    """Detect failure modes from diagnostics for aggregate counting."""
    modes: list[str] = []
    if not rule.has_final_answer:
        modes.append("no_final_answer")
    if not rule.format_valid:
        modes.append("invalid_format")
    if rule.required_reference_coverage < 1.0:
        modes.append("missing_required_references")
    if rule.missing_reference_ids:
        modes.append("no_citations")
    if graph.witness_evidence_coverage is not None and graph.witness_evidence_coverage < 0.5:
        modes.append("low_evidence_coverage")
    if graph.intermediate_claim_coverage is not None and graph.intermediate_claim_coverage < 0.5:
        modes.append("low_intermediate_claim_coverage")
    if is_correct is False:
        modes.append("incorrect_final_claim")
    elif is_correct is None:
        modes.append("correctness_judge_not_available")
    return modes


# ---------------------------------------------------------------------------
# Capability Heads
# ---------------------------------------------------------------------------

def _bounded_mean(values: list[float | None]) -> float | None:
    """Fixed simple mean of non-None values, clamped to [0, 1]. Returns None if all None."""
    present = [v for v in values if v is not None]
    if not present:
        return None
    mean = sum(present) / len(present)
    return round(max(0.0, min(1.0, mean)), 4)


def compute_capability_scores(
    *,
    rule: RuleDiagnostics,
    graph: GraphJudgeResult,
    axis_scores: dict[str, float | None],
    tool_use_result: ToolUseJudgeResult | None,
) -> CapabilityScores:
    """Compute 5 capability head scores from rule + graph + axis_scores.

    Pure function — no external calls, fully deterministic.
    """
    # 1. figure_grounding = use_of_references
    figure_grounding = axis_scores.get("use_of_references")

    # 2. scientific_reasoning = 0.7 * intermediate_claim_coverage + 0.3 * synthesis_of_information
    if not rule.has_required_intermediate_claims:
        scientific_reasoning = None
    else:
        ic = graph.intermediate_claim_coverage
        syn = axis_scores.get("synthesis_of_information")
        if ic is not None and syn is not None:
            scientific_reasoning = round(max(0.0, min(1.0, 0.7 * ic + 0.3 * syn)), 4)
        elif ic is not None:
            scientific_reasoning = ic
        elif syn is not None:
            scientific_reasoning = syn
        else:
            scientific_reasoning = None

    # 3. report_quality = mean(explicit_requirements, communication_quality, instruction_following)
    report_quality = _bounded_mean([
        axis_scores.get("explicit_requirements"),
        axis_scores.get("communication_quality"),
        axis_scores.get("instruction_following"),
    ])

    # 4. tool_use_quality — from tool-use judge
    tool_use = tool_use_result.tool_use_quality if tool_use_result else None

    # 5. extra_exploration = extra_exploration_quality axis score
    extra_exploration = axis_scores.get("extra_exploration_quality")

    return CapabilityScores(
        figure_grounding=figure_grounding,
        scientific_reasoning=scientific_reasoning,
        report_quality=report_quality,
        tool_use_quality=tool_use,
        extra_exploration=extra_exploration,
    )


__all__ = [
    "COMMUNICATION_ITEMS",
    "COMMUNICATION_JUDGE_SYSTEM_PROMPT",
    "CORRECTNESS_ITEMS",
    "CORRECTNESS_JUDGE_SYSTEM_PROMPT",
    "EXPLORATION_GATE",
    "EXPLORATION_ITEMS",
    "EXPLORATION_JUDGE_SYSTEM_PROMPT",
    "GRAPH_JUDGE_SYSTEM_PROMPT",
    "INSTRUCTION_ITEMS",
    "INSTRUCTION_JUDGE_SYSTEM_PROMPT",
    "REASONING_ITEMS",
    "REASONING_JUDGE_SYSTEM_PROMPT",
    "REQUIREMENT_ITEMS",
    "REQUIREMENT_JUDGE_SYSTEM_PROMPT",
    "TOOL_USE_JUDGE_SYSTEM_PROMPT",
    "_aggregate_axis_score",
    "_aggregate_graph_judge_output",
    "_aggregate_tool_use_judge_output",
    "_bbox_iou",
    "_bounded_mean",
    "_compute_final_claim_correct",
    "_compute_use_of_references",
    "_enrich_item_scores",
    "_extract_judgeable_actions",
    "_raw_label_to_numeric",
    "_run_axis_judge",
    "build_communication_judge_input",
    "build_correctness_judge_input",
    "build_exploration_judge_input",
    "build_graph_judge_input",
    "build_graph_judge_messages",
    "build_instruction_judge_input",
    "build_reasoning_judge_input",
    "build_requirement_judge_input",
    "build_tool_use_judge_input",
    "build_tool_use_judge_messages",
    "compute_capability_scores",
    "detect_failure_modes",
    "grade_deterministic",
    "grade_graph",
    "grade_graph_rule_based",
    "grade_graph_with_llm",
    "grade_tool_use_with_llm",
    "grade_trajectory",
    "run_correctness_judge",
    "run_llm_graph_judge",
    "run_llm_tool_use_judge",
    "validate_graph_judge_output",
    "validate_graph_judge_result",
]
