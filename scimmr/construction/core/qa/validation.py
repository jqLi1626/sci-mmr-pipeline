"""Validation and fallback helpers for QA generation."""

from __future__ import annotations

import re
from typing import Any

from scimmr.construction.core.qa.constants import (
    QUESTION_RUBRIC_DIMENSIONS,
    QUESTION_RUBRIC_PASSING_SCORE,
)
from scimmr.construction.core.qa.reference_aliases import normalize_reference_mentions
from scimmr.construction.core.qa.trajectory import (
    _default_response_requirements,
    _dependency_pairs_from_steps,
    _required_intermediate_node_ids_from_steps,
)

_QUESTION_META_REASONING_PATTERNS: tuple[str, ...] = (
    r"中间结论",
    r"依赖关系",
    r"整体判断",
    r"逐步展开",
    r"逐步说明",
    r"intermediate conclusion",
    r"dependency relationship",
    r"overall judgment",
    r"step by step",
)

_QUESTION_PROOF_PATTERNS: tuple[str, ...] = (
    r"如何论证",
    r"为什么能说明",
    r"为何表明",
    r"不仅.{0,40}而且",
    r"体现.{0,20}兼容",
    r"how can (?:one|we|you) prove",
    r"why does (?:this|that|it) show",
    r"not only.{0,80}but also",
)

_QUESTION_COLLECTIVE_REFERENCE_PATTERNS: tuple[str, ...] = (
    r"\b(?:the|these|those|provided|selected|current)\s+materials\b",
    r"\b(?:the|these|those|provided|selected|current)\s+figures\b",
    r"\b(?:the|these|those|provided|selected|current)\s+tables\b",
    r"\b(?:the|these|those|provided|selected|current)\s+figures?\s*(?:and|/)\s*tables?\b",
)


def _question_has_meta_reasoning_leak(question: str) -> bool:
    q = (question or "").strip()
    if not q:
        return False
    for pat in _QUESTION_META_REASONING_PATTERNS:
        if re.search(pat, q, flags=re.IGNORECASE):
            return True
    return False


def _question_is_proof_style(question: str) -> bool:
    q = (question or "").strip()
    if not q:
        return False
    for pat in _QUESTION_PROOF_PATTERNS:
        if re.search(pat, q, flags=re.IGNORECASE):
            return True
    return False


def _question_has_duplicate_anchor_cluster(question: str) -> bool:
    q = str(question or "").strip()
    if not q:
        return False
    return bool(
        re.search(
            r"\b(?P<anchor>(?:Figure|Table)\s+\d+[A-Z]?)\b(?:\s*(?:,|and|with)\s*)+\b(?P=anchor)\b",
            q,
            flags=re.IGNORECASE,
        )
    )


def _reference_anchor_pattern(label: str) -> re.Pattern[str] | None:
    normalized = re.sub(r"\s+", " ", str(label or "").strip())
    match = re.match(r"^(Figure|Table)\s+(\d+)([A-Za-z]?)$", normalized, flags=re.IGNORECASE)
    if not match:
        return None
    kind = match.group(1)
    number = match.group(2)
    suffix = match.group(3)
    return re.compile(
        rf"\b{re.escape(kind)}\s+{re.escape(number)}{re.escape(suffix)}\b",
        flags=re.IGNORECASE,
    )


def _anchor_sequence_item_matches(token: str, target_number: int, target_suffix: str) -> bool:
    normalized = re.sub(r"\s+", "", str(token or "").strip())
    if not normalized:
        return False
    exact_match = re.fullmatch(r"(\d+)([A-Za-z]?)", normalized, flags=re.IGNORECASE)
    if exact_match:
        return int(exact_match.group(1)) == target_number and exact_match.group(2).lower() == target_suffix.lower()
    if target_suffix:
        return False
    range_match = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", normalized, flags=re.IGNORECASE)
    if not range_match:
        return False
    start = int(range_match.group(1))
    end = int(range_match.group(2))
    lo, hi = sorted((start, end))
    return lo <= target_number <= hi


def _reference_anchor_sequence_covered(question: str, kind: str, number: int, suffix: str) -> bool:
    plural = "Figures" if kind.lower() == "figure" else "Tables"
    item_pattern = r"\d+[A-Za-z]?(?:\s*[-–]\s*\d+[A-Za-z]?)?"
    separator_pattern = r"(?:\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+)"
    sequence_pattern = re.compile(
        rf"\b{plural}\s+({item_pattern}(?:{separator_pattern}{item_pattern})+)\b",
        flags=re.IGNORECASE,
    )
    split_pattern = re.compile(separator_pattern, flags=re.IGNORECASE)
    for sequence_match in sequence_pattern.finditer(question):
        sequence_text = str(sequence_match.group(1) or "").strip()
        if not sequence_text:
            continue
        for item in split_pattern.split(sequence_text):
            if _anchor_sequence_item_matches(item, target_number=number, target_suffix=suffix):
                return True
    return False


def _reference_anchor_covered(question: str, label: str) -> bool:
    pattern = _reference_anchor_pattern(label)
    if pattern is None:
        return False
    if pattern.search(question):
        return True
    normalized = re.sub(r"\s+", " ", str(label or "").strip())
    match = re.match(r"^(Figure|Table)\s+(\d+)([A-Za-z]?)$", normalized, flags=re.IGNORECASE)
    if not match:
        return False
    kind = match.group(1)
    number = int(match.group(2))
    suffix = match.group(3)
    if _reference_anchor_sequence_covered(question, kind, number, suffix):
        return True
    if suffix:
        return False
    plural = "Figures" if kind.lower() == "figure" else "Tables"
    range_pattern = re.compile(
        rf"\b{plural}\s+(\d+)\s*[-–]\s*(\d+)\b",
        flags=re.IGNORECASE,
    )
    for range_match in range_pattern.finditer(question):
        start = int(range_match.group(1))
        end = int(range_match.group(2))
        lo, hi = sorted((start, end))
        if lo <= number <= hi:
            return True
    return False


def _question_has_collective_material_reference(question: str) -> bool:
    q = str(question or "").strip()
    if not q:
        return False
    return any(re.search(pattern, q, flags=re.IGNORECASE) for pattern in _QUESTION_COLLECTIVE_REFERENCE_PATTERNS)


def _normalize_text_for_overlap(text: str) -> str:
    return re.sub(r"[\W_]+", "", str(text or "").lower(), flags=re.UNICODE)


def _anchor_label_by_reference_id(reference_aliases: list[dict[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in reference_aliases:
        if not isinstance(item, dict):
            continue
        reference_id = str(item.get("reference_id") or "").strip()
        if not reference_id:
            continue
        label = str(item.get("question_alias_label") or item.get("paper_label") or reference_id).strip()
        if label:
            out[reference_id] = label
    return out


def _format_anchor_text(labels: list[str]) -> str:
    labels = [str(label).strip() for label in labels if str(label).strip()]
    if not labels:
        return "the relevant materials"
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return f"{', '.join(labels[:-1])}, and {labels[-1]}"


def _fallback_observation_questions_for_evidence(
    step: dict[str, Any],
    *,
    sample_count: int,
) -> list[str]:
    ref_ct = len(step.get("source_reference_ids") or [])
    basis_ct = len(step.get("source_basis_ids") or [])
    templates: list[str]
    if basis_ct:
        templates = [
            "Which directly readable pattern in the material should be quantified first?",
            "What observable level, difference, or trend in the material is most important to check before interpretation?",
            "Which local phenomenon in the material should be measured first before bringing in the background knowledge?",
        ]
    else:
        templates = [
            "Which item is higher, larger, or earlier in the relevant material, and by about how much?",
            "What key observable gap, ranking, or trend should be checked first in the relevant material?",
            "Which directly readable pattern in the relevant material should be measured before drawing any conclusion?",
        ]
    eff_count = max(1, int(sample_count))
    out: list[str] = []
    for idx in range(eff_count):
        out.append(templates[idx % len(templates)])
    return out


def _fallback_bridge_question_for_claim(step: dict[str, Any]) -> str:
    dependency_ct = len(step.get("source_node_ids") or [])
    if dependency_ct >= 2:
        return "Given those observations together, what conclusion or interpretive direction is most strongly supported?"
    return "Given that observation, what conclusion or interpretive direction is most strongly supported?"


def _available_basis_ids_for_claim(
    claim_step: dict[str, Any],
    *,
    supporting_observation_dialogues: list[dict[str, Any]] | None = None,
    step_by_node_id: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    basis_ids: list[str] = [
        str(item).strip()
        for item in claim_step.get("source_basis_ids") or []
        if str(item).strip()
    ]
    if supporting_observation_dialogues is not None:
        for dialogue in supporting_observation_dialogues:
            if not isinstance(dialogue, dict):
                continue
            for basis_id in dialogue.get("source_basis_ids") or []:
                basis = str(basis_id).strip()
                if basis and basis not in basis_ids:
                    basis_ids.append(basis)
        return basis_ids
    step_map = step_by_node_id or {}
    for source_node_id in claim_step.get("source_node_ids") or []:
        source_step = step_map.get(str(source_node_id))
        if not isinstance(source_step, dict):
            continue
        for basis_id in source_step.get("source_basis_ids") or []:
            basis = str(basis_id).strip()
            if basis and basis not in basis_ids:
                basis_ids.append(basis)
    return basis_ids


def _fallback_support_diagnostics_for_claim(
    step: dict[str, Any],
    *,
    supporting_observation_dialogues: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    covered_basis_ids = _available_basis_ids_for_claim(
        step,
        supporting_observation_dialogues=supporting_observation_dialogues,
    )
    return {
        "support_status": "sufficient",
        "support_gap_rationale": (
            "The currently selected observations are treated as sufficient for this bridge step in fallback mode."
        ),
        "missing_knowledge_units": [],
        "covered_basis_ids": covered_basis_ids,
    }


def _question_too_close_to_statement(question: str, claim_label: str) -> bool:
    q_norm = _normalize_text_for_overlap(question)
    c_norm = _normalize_text_for_overlap(claim_label)
    if len(c_norm) >= 8 and c_norm in q_norm:
        return True
    claim_tokens = [t for t in re.findall(r"[a-z0-9]+", str(claim_label or "").lower()) if len(t) >= 4]
    q_tokens = set(re.findall(r"[a-z0-9]+", str(question or "").lower()))
    direct_claim_question = re.search(
        r"^\s*(?:does|do|did|is|are|was|were|can|could|should|would|whether)\b",
        str(question or ""),
        flags=re.IGNORECASE,
    )
    if direct_claim_question and len(claim_tokens) >= 2 and all(tok in q_tokens for tok in claim_tokens):
        return True
    if len(claim_tokens) < 3:
        return False
    return sum(tok in q_tokens for tok in claim_tokens) >= max(3, len(claim_tokens) - 1)


def _normalize_reference_ids(
    data: dict[str, Any],
    reference_ids: list[str],
    *,
    min_reference_count: int = 2,
) -> tuple[list[str] | None, str | None]:
    ids = data.get("involved_reference_ids")
    if not isinstance(ids, list):
        return None, "missing involved_reference_ids"
    ids_str = [str(x) for x in ids]
    allow = set(reference_ids)
    ref_len = len(reference_ids)
    if ref_len < min_reference_count:
        return None, f"need at least {min_reference_count} reference figure/table nodes"
    if len(ids_str) != ref_len or set(ids_str) != allow:
        return None, "involved_reference_ids must list exactly all provided ids"
    if any(x not in allow for x in ids_str):
        return None, "involved_reference_ids contains unknown ids"
    return ids_str, None


def _question_covers_all_reference_aliases(
    question: str,
    involved_reference_ids: list[str],
    reference_aliases: list[dict[str, Any]] | None,
) -> tuple[bool, str]:
    if not reference_aliases:
        return True, "ok"
    alias_by_id = {
        str(item.get("reference_id") or "").strip(): str(item.get("question_alias_label") or "").strip()
        for item in reference_aliases
        if isinstance(item, dict) and str(item.get("reference_id") or "").strip()
    }
    missing_labels: list[str] = []
    for reference_id in involved_reference_ids:
        alias_label = alias_by_id.get(str(reference_id))
        if not alias_label:
            continue
        if not _reference_anchor_covered(question, alias_label):
            missing_labels.append(alias_label)
    if missing_labels and _question_has_collective_material_reference(question):
        return True, "ok"
    if missing_labels:
        return False, "question must cover every selected anchor by alias or unambiguous range: " + ", ".join(missing_labels)
    return True, "ok"


def _response_requirements_valid(
    payload: dict[str, Any],
    expected: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    if not isinstance(payload, dict):
        return False, "missing response_requirements"
    required_bool_fields = (
        "require_evidence_attribution",
        "require_dependency_explanation",
        "forbid_direct_final_only",
    )
    for field in required_bool_fields:
        if not isinstance(payload.get(field), bool):
            return False, f"response_requirements.{field} must be boolean"
    min_intermediate = payload.get("min_intermediate_conclusions")
    if not isinstance(min_intermediate, int) or min_intermediate < 1:
        return False, "response_requirements.min_intermediate_conclusions must be >= 1"
    if expected:
        if int(payload.get("min_intermediate_conclusions") or 0) != int(expected.get("min_intermediate_conclusions") or 0):
            return False, "response_requirements.min_intermediate_conclusions must match planner contract"
        for field in required_bool_fields:
            if bool(payload.get(field)) != bool(expected.get(field)):
                return False, f"response_requirements.{field} must match planner contract"
    return True, "ok"


def _question_output_valid(
    data: dict[str, Any],
    reference_ids: list[str],
    preferred_claim_label: str = "",
    intermediate_claim_statements: list[str] | None = None,
    expected_response_requirements: dict[str, Any] | None = None,
    reference_aliases: list[dict[str, Any]] | None = None,
    allow_claim_evaluation: bool = False,
    min_reference_count: int = 2,
) -> tuple[bool, str]:
    q = str(data.get("question") or "").strip()
    if _question_has_meta_reasoning_leak(q):
        return False, "question leaks meta-reasoning protocol"
    if _question_is_proof_style(q):
        return False, "question is phrased like a proof task"
    if _question_has_duplicate_anchor_cluster(q):
        return False, "question repeats the same figure/table anchor"
    if not allow_claim_evaluation and preferred_claim_label and _question_too_close_to_statement(q, preferred_claim_label):
        return False, "question is too close to the preferred claim wording"
    if not allow_claim_evaluation:
        for statement in intermediate_claim_statements or []:
            if statement and _question_too_close_to_statement(q, statement):
                return False, "question is too close to an intermediate claim wording"
    normalized_ids, err = _normalize_reference_ids(
        data,
        reference_ids,
        min_reference_count=min_reference_count,
    )
    if err:
        return False, err
    ok, anchor_reason = _question_covers_all_reference_aliases(
        q,
        normalized_ids or [],
        reference_aliases,
    )
    if not ok:
        return False, anchor_reason
    if len(q) < 12:
        return False, "question is too short"
    if any(k in data for k in ("answer", "reasoning_outline", "hops_description", "trajectory_steps")):
        return False, "question payload must not include answer or reasoning fields"
    ok, rr_reason = _response_requirements_valid(
        data.get("response_requirements"),
        expected_response_requirements,
    )
    if not ok:
        return False, rr_reason
    return True, "ok"


def _fallback_question_payload(
    reference_ids: list[str],
    response_requirements: dict[str, Any] | None = None,
    hint_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selected = list(reference_ids)
    response_requirements = response_requirements or _default_response_requirements([{"step": 1}, {"step": 2}])
    hint_profile = hint_profile or {}
    reference_aliases = [
        item
        for item in hint_profile.get("reference_aliases", [])
        if isinstance(item, dict)
    ]
    normalize = lambda text: normalize_reference_mentions(str(text).strip(), reference_aliases)
    evidence_observation_questions = [
        normalize(x)
        for x in hint_profile.get("evidence_observation_questions", [])
        if normalize(x)
    ]
    evidence_groups = [
        item
        for item in hint_profile.get("evidence_groups", [])
        if isinstance(item, dict)
    ]
    bridge_questions = [
        normalize(x)
        for x in hint_profile.get("bridge_questions", [])
        if normalize(x)
    ]
    alias_label_by_reference_id = _anchor_label_by_reference_id(reference_aliases)
    anchor_labels: list[str] = []
    for reference_id in selected:
        label = alias_label_by_reference_id.get(str(reference_id), str(reference_id))
        if label and label not in anchor_labels:
            anchor_labels.append(label)
    compact_anchor_text = _format_anchor_text(anchor_labels)
    final_claim_text = str(hint_profile.get("final_claim_text") or "").strip()
    target_phrase = "the target conclusion" if final_claim_text else "the overall answer"
    if evidence_groups or bridge_questions:
        question = (
            f"Across {compact_anchor_text}, what evidence-based question needs to be resolved to determine whether {target_phrase} is supported?"
        )
    elif evidence_observation_questions:
        if int(response_requirements.get("min_intermediate_conclusions") or 1) <= 1:
            question = (
                f"Across {compact_anchor_text}, what neutral pattern should be synthesized from the observations to evaluate {target_phrase}?"
            )
        else:
            question = (
                f"Across {compact_anchor_text}, what observable pattern should be established first, "
                f"and how would it constrain whether {target_phrase} is supported?"
            )
    else:
        question = (
            f"Across {compact_anchor_text}, what relationship or pattern must be inferred from the materials to evaluate {target_phrase}?"
        )
    return {
        "question": question,
        "involved_reference_ids": selected,
        "response_requirements": response_requirements,
    }


def _question_rubric_output_valid(data: dict[str, Any]) -> tuple[bool, str]:
    if not isinstance(data, dict):
        return False, "question rubric must be an object"
    dimensions = data.get("dimensions")
    if not isinstance(dimensions, dict):
        return False, "missing dimensions"
    required_ids = QUESTION_RUBRIC_DIMENSIONS
    total_weight = 0.0
    for dim_id in required_ids:
        item = dimensions.get(dim_id)
        if not isinstance(item, dict):
            return False, f"missing dimensions.{dim_id}"
        raw_score = item.get("raw_score")
        max_score = item.get("max_score")
        normalized_score = item.get("normalized_score")
        weight = item.get("weight")
        if not isinstance(raw_score, (int, float)) or raw_score < 0:
            return False, f"dimensions.{dim_id}.raw_score must be >= 0"
        if not isinstance(max_score, (int, float)) or max_score <= 0:
            return False, f"dimensions.{dim_id}.max_score must be > 0"
        if raw_score > max_score + 1e-6:
            return False, f"dimensions.{dim_id}.raw_score must be <= max_score"
        if not isinstance(normalized_score, (int, float)) or not (0 <= float(normalized_score) <= 1):
            return False, f"dimensions.{dim_id}.normalized_score must be 0-1"
        expected_normalized = float(raw_score) / float(max_score)
        if abs(float(normalized_score) - expected_normalized) > 0.02:
            return False, f"dimensions.{dim_id}.normalized_score must match raw_score/max_score"
        if not isinstance(weight, (int, float)) or float(weight) < 0:
            return False, f"dimensions.{dim_id}.weight must be >= 0"
        total_weight += float(weight)
    overall_score = data.get("overall_score")
    if not isinstance(overall_score, (int, float)) or not (0 <= float(overall_score) <= 100):
        return False, "overall_score must be 0-100"
    if total_weight <= 0:
        return False, "rubric dimension weights must sum to > 0"
    if not isinstance(data.get("rewrite_recommended"), bool):
        return False, "rewrite_recommended must be boolean"
    rewrite_recommended = bool(data.get("rewrite_recommended"))
    if overall_score >= QUESTION_RUBRIC_PASSING_SCORE and rewrite_recommended:
        return (
            False,
            f"rewrite_recommended must be false when overall_score >= {QUESTION_RUBRIC_PASSING_SCORE}",
        )
    if not str(data.get("summary") or "").strip():
        return False, "summary must be non-empty"
    issues = data.get("issues")
    if not isinstance(issues, list):
        return False, "issues must be a list"
    if len(issues) > 5:
        return False, "issues must contain at most 5 items"
    for index, issue in enumerate(issues, 1):
        if not isinstance(issue, dict):
            return False, f"issues[{index}] must be an object"
        dimension = str(issue.get("dimension") or "").strip()
        if dimension not in QUESTION_RUBRIC_DIMENSIONS:
            return False, f"issues[{index}].dimension must be a known rubric dimension"
        if str(issue.get("severity") or "").strip() not in {"low", "medium", "high"}:
            return False, f"issues[{index}].severity must be low, medium, or high"
        if not str(issue.get("reason") or "").strip():
            return False, f"issues[{index}].reason must be non-empty"
        if not str(issue.get("fix") or "").strip():
            return False, f"issues[{index}].fix must be non-empty"
    return True, "ok"


def _fallback_question_planner_payload(
    gold_derivation: dict[str, Any],
    *,
    sample_count: int = 3,
) -> dict[str, Any]:
    trajectory = gold_derivation.get("preferred_claim_trajectory") or {}
    execution_plan = gold_derivation.get("preferred_claim_execution_plan") or {}
    steps = execution_plan.get("steps") or trajectory.get("steps") or []
    evidence_dialogues: list[dict[str, Any]] = []
    transition_bridges: list[dict[str, Any]] = []
    eff_sample_count = max(1, int(sample_count))
    for idx, step in enumerate(steps[:-1], 1):
        if not isinstance(step, dict):
            continue
        node_type = str(step.get("derived_node_type") or "").lower()
        if node_type == "evidence":
            sample_questions = _fallback_observation_questions_for_evidence(
                step,
                sample_count=eff_sample_count,
            )
            evidence_dialogues.append(
                {
                    "step": idx,
                    "derived_node_id": str(step.get("derived_node_id") or ""),
                    "derived_statement": str(step.get("derived_statement") or ""),
                    "source_reference_ids": [str(x) for x in step.get("source_reference_ids") or []],
                    "source_basis_ids": [str(x) for x in step.get("source_basis_ids") or []],
                    "key_region": [0.0, 0.0, 1.0, 1.0],
                    "sample_count": eff_sample_count,
                    "samples": [
                        {
                            "sample_index": sample_idx,
                            "observation_question": sample_question,
                        }
                        for sample_idx, sample_question in enumerate(sample_questions, 1)
                    ],
                }
            )
        elif node_type == "claim":
            transition_bridges.append(
                {
                    "step": idx,
                    "derived_node_id": str(step.get("derived_node_id") or ""),
                    "bridge_question": _fallback_bridge_question_for_claim(step),
                    **_fallback_support_diagnostics_for_claim(step),
                }
            )
    return {
        "preferred_claim_id": str(trajectory.get("preferred_claim_id") or ""),
        "preferred_claim_label": str(trajectory.get("preferred_claim_label") or ""),
        "evidence_dialogues": evidence_dialogues,
        "transition_bridges": transition_bridges,
    }


def _fallback_standard_payload(
    gold_derivation: dict[str, Any],
    reference_ids: list[str],
) -> dict[str, Any]:
    trajectory = gold_derivation.get("preferred_claim_trajectory") or {}
    execution_plan = gold_derivation.get("preferred_claim_execution_plan") or {}
    steps = execution_plan.get("steps") or []
    step_rows = [
        {
            **step,
            "summary": (
                "Derived from "
                + ", ".join(step.get("source_reference_ids") or step.get("source_basis_ids") or step.get("source_node_ids") or [])
                + f": {step.get('derived_statement', '')}"
            ).strip()
        }
        for step in steps
        if isinstance(step, dict)
    ]
    return {
        "preferred_claim_id": str(trajectory.get("preferred_claim_id") or ""),
        "answer": str(trajectory.get("preferred_claim_label") or ""),
        "reasoning_outline": "Follow the program-extracted canonical trajectory step by step to derive the preferred claim from the figures, tables, and accepted bases.",
        "involved_reference_ids": reference_ids[:3] if len(reference_ids) >= 3 else list(reference_ids),
        "required_intermediate_node_ids": _required_intermediate_node_ids_from_steps(trajectory.get("steps") or []),
        "dependency_pairs": _dependency_pairs_from_steps(trajectory.get("steps") or []),
        "trajectory_steps": step_rows,
    }


def _evidence_dialogue_output_valid(
    data: dict[str, Any],
    evidence_step: dict[str, Any],
    expected_sample_count: int,
) -> tuple[bool, str]:
    if int(data.get("step") or 0) != int(evidence_step.get("step") or 0):
        return False, "evidence dialogue step must match canonical execution plan"
    if str(data.get("derived_node_id") or "") != str(evidence_step.get("derived_node_id") or ""):
        return False, "evidence dialogue derived_node_id must match canonical execution plan"
    source_reference_ids = [str(x) for x in evidence_step.get("source_reference_ids") or []]
    if len(source_reference_ids) != 1:
        return False, "canonical evidence step must contain exactly one source_reference_id"
    sample_count = int(data.get("sample_count") or 0)
    samples = data.get("samples")
    if sample_count != int(expected_sample_count):
        return False, "evidence dialogue sample_count must match requested sample count"
    if not isinstance(samples, list) or len(samples) != sample_count:
        return False, "evidence dialogue samples must align with sample_count"
    key_region = data.get("key_region")
    if not isinstance(key_region, list):
        return False, "key_region must be a list of 4 numbers"
    if len(key_region) != 4:
        return False, "key_region must be a list of 4 numbers"
    for coord in key_region:
        if not isinstance(coord, (int, float)):
            return False, "bbox coordinates must be numbers"
        if coord < 0 or coord > 1:
            return False, "bbox coordinates must be between 0 and 1"
    x_min, y_min, x_max, y_max = key_region
    if x_min >= x_max or y_min >= y_max:
        return False, "bbox must have x_min < x_max and y_min < y_max"
    seen: set[str] = set()
    for sample_idx, sample in enumerate(samples, 1):
        if not isinstance(sample, dict):
            return False, "invalid evidence dialogue sample item"
        if int(sample.get("sample_index") or 0) != sample_idx:
            return False, "sample_index must be consecutive from 1"
        observation_question = str(sample.get("observation_question") or "").strip()
        if not observation_question:
            return False, "observation_question must be non-empty"
        norm = _normalize_text_for_overlap(observation_question)
        if norm in seen:
            return False, "observation questions must be distinct within one evidence step"
        seen.add(norm)
    return True, "ok"


def _transition_question_output_valid(
    data: dict[str, Any],
    claim_step: dict[str, Any],
    *,
    supporting_observation_dialogues: list[dict[str, Any]] | None = None,
    step_by_node_id: dict[str, dict[str, Any]] | None = None,
) -> tuple[bool, str]:
    if int(data.get("step") or 0) != int(claim_step.get("step") or 0):
        return False, "transition question step must match canonical execution plan"
    if str(data.get("derived_node_id") or "") != str(claim_step.get("derived_node_id") or ""):
        return False, "transition question derived_node_id must match canonical execution plan"
    if not str(data.get("bridge_question") or "").strip():
        return False, "bridge_question must be non-empty"
    support_status = str(data.get("support_status") or "").strip().lower()
    if support_status not in {"sufficient", "insufficient"}:
        return False, "support_status must be sufficient or insufficient"
    if not str(data.get("support_gap_rationale") or "").strip():
        return False, "support_gap_rationale must be non-empty"
    missing_knowledge_units = data.get("missing_knowledge_units")
    if not isinstance(missing_knowledge_units, list):
        return False, "missing_knowledge_units must be a list"
    cleaned_missing_units = [str(item).strip() for item in missing_knowledge_units if str(item).strip()]
    if len(cleaned_missing_units) != len(missing_knowledge_units):
        return False, "missing_knowledge_units must not contain empty items"
    if support_status == "sufficient" and cleaned_missing_units:
        return False, "missing_knowledge_units must be empty when support_status is sufficient"
    if support_status == "insufficient" and not cleaned_missing_units:
        return False, "missing_knowledge_units must be non-empty when support_status is insufficient"
    covered_basis_ids = data.get("covered_basis_ids")
    if not isinstance(covered_basis_ids, list):
        return False, "covered_basis_ids must be a list"
    cleaned_covered_basis_ids = [str(item).strip() for item in covered_basis_ids if str(item).strip()]
    if len(cleaned_covered_basis_ids) != len(covered_basis_ids):
        return False, "covered_basis_ids must not contain empty ids"
    available_basis_ids = set(
        _available_basis_ids_for_claim(
            claim_step,
            supporting_observation_dialogues=supporting_observation_dialogues,
            step_by_node_id=step_by_node_id,
        )
    )
    if any(basis_id not in available_basis_ids for basis_id in cleaned_covered_basis_ids):
        return False, "covered_basis_ids must come from the available basis ids for this claim step"
    return True, "ok"


def _question_planner_output_valid(
    data: dict[str, Any],
    canonical_trajectory: dict[str, Any],
) -> tuple[bool, str]:
    preferred_claim_id = str(data.get("preferred_claim_id") or "").strip()
    expected_claim_id = str(canonical_trajectory.get("preferred_claim_id") or "").strip()
    if not preferred_claim_id:
        return False, "missing preferred_claim_id"
    if expected_claim_id and preferred_claim_id != expected_claim_id:
        return False, "preferred_claim_id must match canonical trajectory"
    if not str(data.get("preferred_claim_label") or "").strip():
        return False, "preferred_claim_label must be non-empty"

    canonical_steps = canonical_trajectory.get("steps")
    if not isinstance(canonical_steps, list) or not canonical_steps:
        return False, "missing canonical trajectory steps"

    expected_evidence_steps = [
        step for step in canonical_steps[:-1]
        if isinstance(step, dict) and str(step.get("derived_node_type") or "").lower() == "evidence"
    ]
    expected_claim_steps = [
        step for step in canonical_steps[:-1]
        if isinstance(step, dict) and str(step.get("derived_node_type") or "").lower() == "claim"
    ]
    canonical_step_by_node_id = {
        str(step.get("derived_node_id") or ""): step
        for step in canonical_steps
        if isinstance(step, dict) and str(step.get("derived_node_id") or "").strip()
    }

    evidence_dialogues = data.get("evidence_dialogues")
    transition_bridges = data.get("transition_bridges")
    if not isinstance(evidence_dialogues, list) or not isinstance(transition_bridges, list):
        return False, "missing evidence_dialogues or transition_bridges"
    if len(evidence_dialogues) != len(expected_evidence_steps):
        return False, "evidence_dialogues must cover every non-final evidence step"
    if len(transition_bridges) != len(expected_claim_steps):
        return False, "transition_bridges must cover every non-final claim step"

    for actual, expected in zip(evidence_dialogues, expected_evidence_steps, strict=False):
        if not isinstance(actual, dict) or not isinstance(expected, dict):
            return False, "invalid evidence dialogue item"
        if int(actual.get("step") or 0) != int(expected.get("step") or 0):
            return False, "evidence dialogue steps must follow canonical trajectory order"
        if str(actual.get("derived_node_id") or "") != str(expected.get("derived_node_id") or ""):
            return False, "evidence dialogue derived_node_id must match canonical trajectory"
        if not str(actual.get("derived_statement") or "").strip():
            return False, "evidence dialogue derived_statement must be non-empty"
        expected_reference_ids = [str(x) for x in expected.get("source_reference_ids") or []]
        actual_reference_ids = [str(x) for x in actual.get("source_reference_ids") or []]
        if len(expected_reference_ids) != 1:
            return False, "canonical evidence step must contain exactly one source_reference_id"
        if actual_reference_ids != expected_reference_ids:
            return False, "evidence dialogue source_reference_ids must match canonical trajectory"
        if [str(x) for x in actual.get("source_basis_ids") or []] != [
            str(x) for x in expected.get("source_basis_ids") or []
        ]:
            return False, "evidence dialogue source_basis_ids must match canonical trajectory"
        sample_count = int(actual.get("sample_count") or 0)
        samples = actual.get("samples")
        if sample_count < 1:
            return False, "evidence dialogue sample_count must be >= 1"
        if not isinstance(samples, list) or len(samples) != sample_count:
            return False, "evidence dialogue samples must align with sample_count"
        ok, reason = _evidence_dialogue_output_valid(actual, expected, sample_count)
        if not ok:
            return False, reason

    for actual, expected in zip(transition_bridges, expected_claim_steps, strict=False):
        if not isinstance(actual, dict) or not isinstance(expected, dict):
            return False, "invalid bridge question item"
        if int(actual.get("step") or 0) != int(expected.get("step") or 0):
            return False, "bridge question steps must follow canonical trajectory order"
        if str(actual.get("derived_node_id") or "") != str(expected.get("derived_node_id") or ""):
            return False, "bridge question derived_node_id must match canonical trajectory"
        supporting_observation_dialogues = [
            item
            for item in evidence_dialogues
            if isinstance(item, dict) and str(item.get("derived_node_id") or "") in {str(x) for x in expected.get("source_node_ids") or []}
        ]
        ok, reason = _transition_question_output_valid(
            actual,
            expected,
            supporting_observation_dialogues=supporting_observation_dialogues,
            step_by_node_id=canonical_step_by_node_id,
        )
        if not ok:
            return False, reason

    return True, "ok"


def _standard_output_valid(
    data: dict[str, Any],
    reference_ids: list[str],
    canonical_trajectory: dict[str, Any],
    canonical_execution_plan: dict[str, Any],
    *,
    min_reference_count: int = 2,
) -> tuple[bool, str]:
    preferred_claim_id = str(data.get("preferred_claim_id") or "").strip()
    expected_claim_id = str(canonical_trajectory.get("preferred_claim_id") or "").strip()
    if not preferred_claim_id:
        return False, "missing preferred_claim_id"
    if expected_claim_id and preferred_claim_id != expected_claim_id:
        return False, "preferred_claim_id must match canonical trajectory"
    _, err = _normalize_reference_ids(
        data,
        reference_ids,
        min_reference_count=min_reference_count,
    )
    if err:
        return False, err
    steps = data.get("trajectory_steps")
    canonical_steps = canonical_trajectory.get("steps")
    expected_plan_steps = canonical_execution_plan.get("steps")
    if (
        not isinstance(steps, list)
        or not isinstance(canonical_steps, list)
        or not canonical_steps
        or not isinstance(expected_plan_steps, list)
        or len(expected_plan_steps) != len(canonical_steps)
    ):
        return False, "missing canonical trajectory steps"
    if len(steps) != len(canonical_steps):
        return False, "trajectory_steps must align 1:1 with canonical trajectory"
    for idx, (step, expected, expected_plan) in enumerate(zip(steps, canonical_steps, expected_plan_steps, strict=False), 1):
        if not isinstance(step, dict) or not isinstance(expected, dict) or not isinstance(expected_plan, dict):
            return False, "invalid trajectory step item"
        if int(step.get("step") or 0) != idx:
            return False, "trajectory step numbers must be consecutive"
        if str(step.get("derived_node_id") or "") != str(expected.get("derived_node_id") or ""):
            return False, "derived_node_id must follow canonical trajectory order"
        if str(step.get("derived_node_type") or "") != str(expected.get("derived_node_type") or ""):
            return False, "derived_node_type must match canonical trajectory"
        if (
            str(expected.get("derived_node_type") or "").lower() == "evidence"
            and len([str(x) for x in expected.get("source_reference_ids") or []]) != 1
        ):
            return False, "canonical evidence step must contain exactly one source_reference_id"
        if set(str(x) for x in step.get("source_node_ids") or []) != set(str(x) for x in expected.get("source_node_ids") or []):
            return False, "source_node_ids must match canonical trajectory"
        if set(str(x) for x in step.get("source_reference_ids") or []) != set(str(x) for x in expected.get("source_reference_ids") or []):
            return False, "source_reference_ids must match canonical trajectory"
        if set(str(x) for x in step.get("source_basis_ids") or []) != set(str(x) for x in expected.get("source_basis_ids") or []):
            return False, "source_basis_ids must match canonical trajectory"
        if str(step.get("step_kind") or "") != str(expected_plan.get("step_kind") or ""):
            return False, "step_kind must match canonical execution plan"
        if set(int(x) for x in step.get("dependency_step_ids") or []) != set(int(x) for x in expected_plan.get("dependency_step_ids") or []):
            return False, "dependency_step_ids must match canonical execution plan"
        if bool(step.get("requires_all_inputs")) is not True:
            return False, "requires_all_inputs must be true"
        if not str(step.get("summary") or "").strip():
            return False, "trajectory step summary must be non-empty"
    if str(steps[-1].get("derived_node_id") or "") != expected_claim_id:
        return False, "final trajectory step must derive preferred claim"
    expected_intermediate_ids = _required_intermediate_node_ids_from_steps([step for step in canonical_steps if isinstance(step, dict)])
    actual_intermediate_ids = [str(x) for x in data.get("required_intermediate_node_ids") or []]
    if actual_intermediate_ids != expected_intermediate_ids:
        return False, "required_intermediate_node_ids must match canonical rubric"
    expected_pairs = _dependency_pairs_from_steps([step for step in canonical_steps if isinstance(step, dict)])
    actual_pairs = data.get("dependency_pairs")
    if not isinstance(actual_pairs, list):
        return False, "dependency_pairs must be a list"
    actual_pair_tuples = [
        (str(item.get("from_node_id") or ""), str(item.get("to_node_id") or ""))
        for item in actual_pairs
        if isinstance(item, dict)
    ]
    expected_pair_tuples = [
        (str(item.get("from_node_id") or ""), str(item.get("to_node_id") or ""))
        for item in expected_pairs
    ]
    if actual_pair_tuples != expected_pair_tuples:
        return False, "dependency_pairs must match canonical rubric"
    return True, "ok"


__all__ = [
    "_question_rubric_output_valid",
    "_evidence_dialogue_output_valid",
    "_fallback_question_payload",
    "_fallback_question_planner_payload",
    "_fallback_standard_payload",
    "_question_output_valid",
    "_question_planner_output_valid",
    "_standard_output_valid",
    "_transition_question_output_valid",
]
