"""LLM-backed QA planner/question/standard-answer generation."""

from __future__ import annotations

from copy import deepcopy
import json
import logging
import re
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from scimmr.construction.core.qa.constants import QUESTION_RUBRIC_DIMENSION_WEIGHTS
from scimmr.construction.core.qa.prompts import (
    _protected_claim_statements,
    build_evidence_dialogue_prompt,
    build_question_prompt_from_planner,
    build_question_rubric_prompt,
    build_question_rewrite_prompt,
    build_standard_trajectory_prompt,
    build_transition_bridge_prompt,
)
from scimmr.construction.prompts.registry import get_qa_prompt_bundle, resolve_discipline
from scimmr.construction.core.qa.reference_aliases import (
    build_question_reference_aliases,
    normalize_reference_mentions,
    normalize_reference_mentions_in_data,
)
from scimmr.construction.core.qa.trajectory import _default_response_requirements, _preferred_claim_label
from scimmr.construction.core.qa.validation import (
    _evidence_dialogue_output_valid,
    _fallback_question_payload,
    _fallback_question_planner_payload,
    _fallback_standard_payload,
    _question_output_valid,
    _question_planner_output_valid,
    _question_rubric_output_valid,
    _standard_output_valid,
    _transition_question_output_valid,
)
from scimmr.construction.core.viz.edge_gallery import infer_images_dir
from scimmr.construction.schemas.multihop_qa import (
    MULTIHOP_QA_EVIDENCE_DIALOGUE_SAMPLE_JSON_SCHEMA,
    MULTIHOP_QA_QUESTION_JSON_SCHEMA,
    MULTIHOP_QA_QUESTION_RUBRIC_JSON_SCHEMA,
    MULTIHOP_QA_STANDARD_JSON_SCHEMA,
    MULTIHOP_QA_TRANSITION_BRIDGE_JSON_SCHEMA,
)
from scimmr.construction.shared.config import TEXT_MODEL, VISION_MODEL
from scimmr.construction.shared.json_parse import extract_json_object
from scimmr.construction.shared.llm import (
    build_llm,
    build_multimodal_user_content,
    invoke_llm,
    invoke_structured_llm,
    message_text,
)
from scimmr.construction.shared.reference_nodes import resolve_reference_media_paths

logger = logging.getLogger(__name__)
_QA_MODE_CODE_AUDIT = "code_audit"


def _is_code_audit_doc(doc: dict[str, Any]) -> bool:
    return str(doc.get("qa_mode") or "").strip().lower() == _QA_MODE_CODE_AUDIT


def _append_code_audit_contract(user_prompt: str, doc: dict[str, Any]) -> str:
    if not _is_code_audit_doc(doc):
        return user_prompt
    contract = doc.get("code_execution_contract") if isinstance(doc.get("code_execution_contract"), dict) else {}
    return (
        f"{user_prompt}\n\n"
        "Additional qa_mode='code_audit' contract JSON. The generated question and answer must stay solvable by these concrete code operations:\n"
        f"{json.dumps(contract, ensure_ascii=False, indent=2)}"
    )


def _generate_structured_json_with_retry(
    llm: Any,
    schema: dict[str, Any],
    base_messages: list[Any],
    *,
    validator: Any,
    structured_agent: str,
    text_agent: str,
    required_fields_hint: str,
    fallback: dict[str, Any],
) -> dict[str, Any]:
    feedback = ""
    last_data: dict[str, Any] | None = None
    last_error = ""
    last_raw_preview = ""
    last_validation_reason = ""
    for attempt in range(1, 4):
        messages = list(base_messages)
        if feedback:
            messages.append(HumanMessage(content=feedback))
        raw = ""
        try:
            structured = invoke_structured_llm(
                llm,
                schema,
                messages,
                agent=structured_agent,
                method="json_schema",
                strict=True,
            )
            parsed = structured.get("parsed")
            if isinstance(parsed, dict):
                data = parsed
            else:
                logger.warning("%s returned no parsed dict; falling back", structured_agent)
                reply = invoke_llm(llm, messages, agent=text_agent)
                raw = message_text(reply)
                data = extract_json_object(raw)
        except Exception as exc:
            logger.warning("%s failed; falling back to text JSON parse: %s", structured_agent, exc)
            reply = invoke_llm(llm, messages, agent=text_agent)
            raw = message_text(reply)
            try:
                data = extract_json_object(raw)
            except Exception as parse_exc:
                last_error = str(parse_exc)
                last_raw_preview = raw[:800]
                feedback = (
                    "Your previous output was not valid JSON: "
                    f"{parse_exc}. Do not output markdown headings, bullet lists, or explanatory text. "
                    f"Return exactly one JSON object containing the fields {required_fields_hint}."
                )
                logger.warning(
                    "%s regenerate attempt=%d reason=%s raw_preview=%r",
                    text_agent,
                    attempt,
                    parse_exc,
                    last_raw_preview[:240],
                )
                continue
        last_data = data
        ok, reason = validator(data)
        if ok:
            return data
        last_validation_reason = reason
        feedback = (
            "Your previous output failed program validation: "
            f"{reason}. Rewrite it to satisfy the constraints and keep returning exactly one JSON object."
        )
        logger.warning("%s regenerate attempt=%d reason=%s", text_agent, attempt, reason)
    fallback = dict(fallback)
    if last_data:
        fallback["_last_invalid_payload"] = last_data
    if last_error:
        fallback["_error"] = last_error
    if last_validation_reason:
        fallback["_validation_error"] = last_validation_reason
    if last_raw_preview:
        fallback["_raw_preview"] = last_raw_preview
    return fallback


def _execution_steps(gold_derivation: dict[str, Any]) -> list[dict[str, Any]]:
    execution_plan = gold_derivation.get("preferred_claim_execution_plan") or {}
    return [step for step in execution_plan.get("steps") or [] if isinstance(step, dict)]


def _reference_image_paths(doc: dict[str, Any], reference_ids: list[str]) -> list[Path]:
    refs = {str(node.get("id") or ""): node for node in doc.get("nodes") or [] if isinstance(node, dict)}
    paths: list[Path] = []
    images_dir: Path | None = None
    graph_base_dir_raw = str(doc.get("_graph_base_dir") or "").strip()
    graph_base_dir = Path(graph_base_dir_raw).expanduser().resolve() if graph_base_dir_raw else None
    for ref_id in reference_ids:
        node = refs.get(str(ref_id))
        if not isinstance(node, dict):
            continue
        if images_dir is None:
            images_dir = infer_images_dir(doc, graph_base_dir or Path(str(doc.get("content_list_path") or ".")))
        for path in resolve_reference_media_paths(node, images_dir=images_dir, base_dir=graph_base_dir):
            if path.is_file() and path not in paths:
                paths.append(path)
    if not paths:
        raise ValueError(
            f"Reference ids {reference_ids} did not resolve to usable image files; the evidence-level VLM planner cannot run."
        )
    return paths


def _generate_evidence_dialogue_batch_with_vlm(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    evidence_step: dict[str, Any],
    *,
    discipline: str,
    reference_aliases: list[dict[str, str]] | None = None,
    model: str | None = None,
    temperature: float = 0.4,
    sample_count: int,
) -> dict[str, Any]:
    llm = build_llm(model or VISION_MODEL, temperature)
    resolved_discipline = resolve_discipline(discipline)
    evidence_system = get_qa_prompt_bundle(resolved_discipline)["_EVIDENCE_DIALOGUE_SYSTEM"]
    image_paths = _reference_image_paths(doc, [str(x) for x in evidence_step.get("source_reference_ids") or []])
    user_text = build_evidence_dialogue_prompt(
        doc,
        gold_derivation,
        evidence_step,
        sample_count=sample_count,
        reference_aliases=reference_aliases,
        discipline=resolved_discipline,
    )
    payload = _generate_structured_json_with_retry(
        llm,
        MULTIHOP_QA_EVIDENCE_DIALOGUE_SAMPLE_JSON_SCHEMA,
        [
            SystemMessage(content=evidence_system),
            HumanMessage(content=build_multimodal_user_content(user_text, image_paths)),
        ],
        validator=lambda data: _evidence_dialogue_output_valid(data, evidence_step, sample_count),
        structured_agent="scimmr.construction.multihop_evidence_dialogue_structured",
        text_agent="scimmr.construction.multihop_evidence_dialogue",
        required_fields_hint="step, derived_node_id, key_region, sample_count, samples",
        fallback={
            "step": int(evidence_step.get("step") or 0),
            "derived_node_id": str(evidence_step.get("derived_node_id") or ""),
            "key_region": [0.0, 0.0, 1.0, 1.0],
            "sample_count": sample_count,
            "samples": [],
        },
    )
    key_region = payload.get("key_region")
    payload["key_region"] = [float(coord) for coord in key_region] if isinstance(key_region, list) and len(key_region) == 4 else []
    for sample in payload.get("samples", []):
        if not isinstance(sample, dict):
            continue
        sample["observation_question"] = normalize_reference_mentions(
            str(sample.get("observation_question") or "").strip(),
            reference_aliases or [],
        )
    return payload


def _generate_transition_bridge_with_llm(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    claim_step: dict[str, Any],
    supporting_observation_dialogues: list[dict[str, Any]] | None = None,
    *,
    discipline: str,
    reference_aliases: list[dict[str, str]] | None = None,
    model: str | None = None,
    temperature: float = 0.2,
) -> dict[str, Any]:
    llm = build_llm(model or TEXT_MODEL, temperature)
    resolved_discipline = resolve_discipline(discipline)
    bridge_system = get_qa_prompt_bundle(resolved_discipline)["_TRANSITION_BRIDGE_SYSTEM"]
    user = build_transition_bridge_prompt(
        doc,
        gold_derivation,
        claim_step,
        supporting_observation_dialogues=supporting_observation_dialogues,
        reference_aliases=reference_aliases,
        discipline=resolved_discipline,
    )
    payload = _generate_structured_json_with_retry(
        llm,
        MULTIHOP_QA_TRANSITION_BRIDGE_JSON_SCHEMA,
        [
            SystemMessage(content=bridge_system),
            HumanMessage(content=user),
        ],
        validator=lambda data: _transition_question_output_valid(
            data,
            claim_step,
            supporting_observation_dialogues=supporting_observation_dialogues,
        ),
        structured_agent="scimmr.construction.multihop_transition_bridge_structured",
        text_agent="scimmr.construction.multihop_transition_bridge",
        required_fields_hint=(
            "step, derived_node_id, bridge_question, support_status, "
            "support_gap_rationale, missing_knowledge_units, covered_basis_ids"
        ),
        fallback={
            "step": int(claim_step.get("step") or 0),
            "derived_node_id": str(claim_step.get("derived_node_id") or ""),
            "bridge_question": "",
            "support_status": "sufficient",
            "support_gap_rationale": "Fallback bridge payload could not be generated.",
            "missing_knowledge_units": [],
            "covered_basis_ids": [str(x) for x in claim_step.get("source_basis_ids") or []],
        },
    )
    payload["bridge_question"] = normalize_reference_mentions(
        str(payload.get("bridge_question") or "").strip(),
        reference_aliases or [],
    )
    payload["support_status"] = str(payload.get("support_status") or "").strip().lower()
    payload["support_gap_rationale"] = str(payload.get("support_gap_rationale") or "").strip()
    payload["missing_knowledge_units"] = [
        str(item).strip()
        for item in payload.get("missing_knowledge_units") or []
        if str(item).strip()
    ]
    payload["covered_basis_ids"] = [
        str(item).strip()
        for item in payload.get("covered_basis_ids") or []
        if str(item).strip()
    ]
    return payload


def generate_question_planner_with_llm(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
    *,
    discipline: str,
    model: str | None = None,
    temperature: float = 0.2,
    micro_question_samples: int = 3,
    evidence_dialogue_cache: dict[tuple[Any, ...], dict[str, Any]] | None = None,
    transition_bridge_cache: dict[tuple[Any, ...], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    canonical_trajectory = gold_derivation.get("preferred_claim_trajectory") or {}
    steps = _execution_steps(gold_derivation)
    sample_count = max(1, int(micro_question_samples))
    reference_aliases = build_question_reference_aliases(doc, figure_ids)
    fallback = _fallback_question_planner_payload(
        gold_derivation,
        sample_count=sample_count,
    )

    evidence_dialogues: list[dict[str, Any]] = []
    transition_bridges: list[dict[str, Any]] = []
    for step in steps[:-1]:
        step_kind = str(step.get("step_kind") or "")
        if step_kind == "observation":
            cache_key = (
                step_kind,
                str(step.get("derived_node_id") or ""),
                tuple(sorted(str(x) for x in step.get("source_reference_ids") or [])),
                tuple(sorted(str(x) for x in step.get("source_basis_ids") or [])),
            )
            cached_payload = evidence_dialogue_cache.get(cache_key) if evidence_dialogue_cache is not None else None
            if cached_payload is None:
                sample_payload = _generate_evidence_dialogue_batch_with_vlm(
                    doc,
                    gold_derivation,
                    step,
                    discipline=discipline,
                    reference_aliases=reference_aliases,
                    model=model,
                    temperature=temperature,
                    sample_count=sample_count,
                )
                if evidence_dialogue_cache is not None:
                    evidence_dialogue_cache[cache_key] = deepcopy(sample_payload)
            else:
                sample_payload = deepcopy(cached_payload)
            evidence_dialogues.append(
                {
                    "step": int(step.get("step") or 0),
                    "derived_node_id": str(step.get("derived_node_id") or ""),
                    "derived_statement": normalize_reference_mentions(
                        str(step.get("derived_statement") or ""),
                        reference_aliases,
                    ),
                    "source_reference_ids": [str(x) for x in step.get("source_reference_ids") or []],
                    "source_basis_ids": [str(x) for x in step.get("source_basis_ids") or []],
                    "key_region": [float(coord) for coord in sample_payload.get("key_region", [])],
                    "sample_count": int(sample_payload.get("sample_count") or sample_count),
                    "samples": [
                        {
                            "sample_index": int(item.get("sample_index") or 0),
                            "observation_question": normalize_reference_mentions(
                                str(item.get("observation_question") or "").strip(),
                                reference_aliases,
                            ),
                        }
                        for item in sample_payload.get("samples", [])
                        if isinstance(item, dict)
                    ],
                }
            )
        elif step_kind == "intermediate_claim":
            supporting_observation_dialogues = [
                item
                for item in evidence_dialogues
                if str(item.get("derived_node_id") or "") in {str(x) for x in step.get("source_node_ids") or []}
            ]
            cache_key = (
                step_kind,
                str(step.get("derived_node_id") or ""),
                tuple(sorted(str(x) for x in step.get("source_node_ids") or [])),
                tuple(sorted(str(x) for x in step.get("source_basis_ids") or [])),
            )
            cached_payload = transition_bridge_cache.get(cache_key) if transition_bridge_cache is not None else None
            if cached_payload is None:
                bridge_payload = _generate_transition_bridge_with_llm(
                    doc,
                    gold_derivation,
                    step,
                    supporting_observation_dialogues=supporting_observation_dialogues,
                    discipline=discipline,
                    reference_aliases=reference_aliases,
                    model=model,
                    temperature=temperature,
                )
                if transition_bridge_cache is not None:
                    transition_bridge_cache[cache_key] = deepcopy(bridge_payload)
            else:
                bridge_payload = deepcopy(cached_payload)
            transition_bridges.append(
                {
                    **bridge_payload,
                    "bridge_question": normalize_reference_mentions(
                        str(bridge_payload.get("bridge_question") or "").strip(),
                        reference_aliases,
                    ),
                }
            )

    planner_payload = {
        "preferred_claim_id": str(canonical_trajectory.get("preferred_claim_id") or ""),
        "preferred_claim_label": str(canonical_trajectory.get("preferred_claim_label") or ""),
        "evidence_dialogues": evidence_dialogues,
        "transition_bridges": transition_bridges,
    }
    ok, reason = _question_planner_output_valid(planner_payload, canonical_trajectory)
    if ok:
        return planner_payload
    logger.warning("assembled evidence-driven planner failed validation; using fallback: %s", reason)
    return fallback


def generate_question_with_llm(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
    planner_payload: dict[str, Any],
    *,
    discipline: str,
    model: str | None = None,
    temperature: float = 0.2,
) -> dict[str, Any]:
    llm = build_llm(model or TEXT_MODEL, temperature)
    resolved_discipline = resolve_discipline(discipline)
    question_system = get_qa_prompt_bundle(resolved_discipline)["_QUESTION_SYSTEM"]
    reference_aliases = build_question_reference_aliases(doc, figure_ids)
    user = build_question_prompt_from_planner(
        doc,
        gold_derivation,
        figure_ids,
        planner_payload,
        discipline=resolved_discipline,
    )
    user = _append_code_audit_contract(user, doc)
    is_code_audit = _is_code_audit_doc(doc)
    min_reference_count = 2
    if is_code_audit:
        question_system = (
            question_system
            + "\n\nAdditional qa_mode='code_audit' requirements:\n"
            "- Write a code-operable audit question that can be answered by running real code on selected table/figure data, a transcribed dataset, digitized plot values, labels, categories, or other structured evidence.\n"
            "- The question must target the focal/final claim represented by code_execution_contract.focal_claim_text when that field is present, but it must not directly restate or closely paraphrase that claim.\n"
            "- Preserve the normal blind-QA non-leakage standard: do not reveal the final conclusion, answer direction, claimed winner, trend direction, or claim wording in advance.\n"
            "- Use every selected reference. Code execution is a supporting verification step for the final claim, not a replacement for the multi-reference claim reasoning.\n"
            "- If code_execution_contract.science_tool_execution_artifact_summary is present, the question should require using the frozen scientific-tool evidence to establish its tool-dependent intermediate conclusion, then use its bridge_to_claim connection to link that conclusion back to the focal/final claim while still hiding implementation package/provider names in the stem.\n"
            "- Include a code-checkable object only when it is necessary for resolving the focal claim. Do not add search or code work that merely verifies incidental reference details without changing the claim judgment.\n"
            "- Do not rewrite the task into a local table-only or retrieval-only task.\n"
            "- Ask one main question in one concise sentence when possible; use at most one short follow-up sentence only if needed.\n"
            "- Keep the stem concise. Do not turn the stem into a long checklist or enumerate the full operation list from code_execution_contract.\n"
            "- Do not name implementation tools, package names, APIs, databases, or search providers in the question stem. Avoid phrases such as pandas, numpy, scipy, RDKit, Biopython, astropy, pymatgen, search, PubChem, ChEMBL, UniProt, NCBI, GEO, RRUFF, SDSS, Gaia, or Serper.\n"
            "- If code_execution_contract.code_operation_anchors or numeric_audit_anchors is non-empty, include only the one or two most important concrete anchors in the question stem unless more are strictly needed to identify the task.\n"
            "- Let code_execution_contract carry most execution detail. The stem should name the central comparison or verification target, not all diagnostics.\n"
            "- Do not ask for a literature-only, mechanism-only, or purely visual explanation that cannot be advanced in the local code environment."
        )
    preferred_claim_label = _preferred_claim_label(gold_derivation)
    trajectory = gold_derivation.get("preferred_claim_trajectory") or {}
    expected_response_requirements = _default_response_requirements(trajectory.get("steps") or [])
    protected_claims = _protected_claim_statements(
        gold_derivation,
        reference_aliases=reference_aliases,
    )
    hint_profile = {
        "evidence_groups": [
            {
                "step": int(dialogue.get("step") or 0),
                "derived_node_id": str(dialogue.get("derived_node_id") or "").strip(),
                "derived_statement": str(dialogue.get("derived_statement") or "").strip(),
                "source_reference_ids": [str(x) for x in dialogue.get("source_reference_ids") or []],
                "source_basis_ids": [str(x) for x in dialogue.get("source_basis_ids") or []],
                "observation_questions": [
                    str(sample.get("observation_question") or "").strip()
                    for sample in dialogue.get("samples", [])
                    if isinstance(sample, dict) and str(sample.get("observation_question") or "").strip()
                ],
            }
            for dialogue in planner_payload.get("evidence_dialogues", [])
            if isinstance(dialogue, dict)
        ],
        "evidence_observation_questions": [
            str(sample.get("observation_question") or "").strip()
            for dialogue in planner_payload.get("evidence_dialogues", [])
            if isinstance(dialogue, dict)
            for sample in dialogue.get("samples", [])
            if isinstance(sample, dict) and str(sample.get("observation_question") or "").strip()
        ],
        "bridge_questions": [
            str(item.get("bridge_question") or "").strip()
            for item in planner_payload.get("transition_bridges", [])
            if isinstance(item, dict) and str(item.get("bridge_question") or "").strip()
        ],
        "reference_aliases": reference_aliases,
        "final_claim_text": protected_claims.get("final_claim") or preferred_claim_label,
    }
    payload = _generate_structured_json_with_retry(
        llm,
        MULTIHOP_QA_QUESTION_JSON_SCHEMA,
        [
            SystemMessage(content=question_system),
            HumanMessage(content=user),
        ],
        validator=lambda data: _question_output_valid(
            data,
            figure_ids,
            preferred_claim_label,
            protected_claims.get("intermediate_claims"),
            expected_response_requirements,
            reference_aliases,
            allow_claim_evaluation=is_code_audit,
            min_reference_count=min_reference_count,
        ),
        structured_agent="scimmr.construction.multihop_question_structured",
        text_agent="scimmr.construction.multihop_question",
        required_fields_hint=(
            "question, involved_reference_ids, response_requirements"
        ),
        fallback=_fallback_question_payload(
            figure_ids,
            expected_response_requirements,
            hint_profile,
        ),
    )
    payload["question"] = normalize_reference_mentions(
        str(payload.get("question") or "").strip(),
        reference_aliases,
    )
    return payload


def rewrite_question_with_llm(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
    planner_payload: dict[str, Any],
    question_payload: dict[str, Any],
    question_llm_rubric: dict[str, Any],
    rewrite_attempts: list[dict[str, Any]] | None = None,
    *,
    discipline: str,
    model: str | None = None,
    temperature: float = 0.2,
) -> dict[str, Any]:
    llm = build_llm(model or TEXT_MODEL, temperature)
    resolved_discipline = resolve_discipline(discipline)
    rewrite_system = get_qa_prompt_bundle(resolved_discipline)["_QUESTION_REWRITE_SYSTEM"]
    is_code_audit = _is_code_audit_doc(doc)
    min_reference_count = 2
    if is_code_audit:
        rewrite_system = (
            rewrite_system
            + "\n\nAdditional qa_mode='code_audit' rewrite requirements:\n"
            "- Preserve the code-operable audit nature of the question.\n"
            "- Preserve the focal/final claim target and the requirement to use all selected references, without restating or closely paraphrasing the hidden claim.\n"
            "- Preserve code-solvability: the rewritten question must still be answerable by extraction, parsing, counting, grouping, ranking, recomputing metrics, fitting, resampling, or related local code operations.\n"
            "- Preserve blind-QA non-leakage: remove answer direction, final-claim wording, and claimed result shape from the stem.\n"
            "- Rewrite toward one main question plus at most one short follow-up sentence.\n"
            "- Remove explicit implementation tool, package, API, or search-provider names from the question stem; those details belong in code_execution_contract and the answer plan.\n"
            "- Remove checklist-style phrasing where the stem enumerates too many execution steps or diagnostics.\n"
            "- Preserve concrete operation/data anchors from code_execution_contract.code_operation_anchors or numeric_audit_anchors when they are available, but keep only the most important one or two anchors in the stem unless more are strictly needed.\n"
            "- Keep the central audit target in scope, but let code_execution_contract carry most execution detail."
        )
    reference_aliases = build_question_reference_aliases(doc, figure_ids)
    user = build_question_rewrite_prompt(
        doc,
        gold_derivation,
        figure_ids,
        planner_payload,
        question_payload,
        question_llm_rubric,
        rewrite_attempts or [],
        discipline=resolved_discipline,
    )
    user = _append_code_audit_contract(user, doc)
    preferred_claim_label = _preferred_claim_label(gold_derivation)
    trajectory = gold_derivation.get("preferred_claim_trajectory") or {}
    expected_response_requirements = question_payload.get("response_requirements") or _default_response_requirements(
        trajectory.get("steps") or []
    )
    protected_claims = _protected_claim_statements(
        gold_derivation,
        reference_aliases=reference_aliases,
    )
    fallback = dict(question_payload)
    fallback.setdefault("response_requirements", expected_response_requirements)
    payload = _generate_structured_json_with_retry(
        llm,
        MULTIHOP_QA_QUESTION_JSON_SCHEMA,
        [
            SystemMessage(content=rewrite_system),
            HumanMessage(content=user),
        ],
        validator=lambda data: _question_output_valid(
            data,
            figure_ids,
            preferred_claim_label,
            protected_claims.get("intermediate_claims"),
            expected_response_requirements,
            reference_aliases,
            allow_claim_evaluation=is_code_audit,
            min_reference_count=min_reference_count,
        ),
        structured_agent="scimmr.construction.multihop_question_rewrite_structured",
        text_agent="scimmr.construction.multihop_question_rewrite",
        required_fields_hint=(
            "question, involved_reference_ids, response_requirements"
        ),
        fallback=fallback,
    )
    payload["question"] = normalize_reference_mentions(
        str(payload.get("question") or "").strip(),
        reference_aliases,
    )
    return payload


def evaluate_question_rubric_with_llm(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
    planner_payload: dict[str, Any],
    question_payload: dict[str, Any],
    *,
    discipline: str,
    model: str | None = None,
    temperature: float = 0.0,
) -> dict[str, Any]:
    llm = build_llm(model or TEXT_MODEL, temperature)
    resolved_discipline = resolve_discipline(discipline)
    rubric_system = get_qa_prompt_bundle(resolved_discipline)["_QUESTION_RUBRIC_SYSTEM"]
    if _is_code_audit_doc(doc):
        rubric_system = (
            rubric_system
            + "\n\nAdditional qa_mode='code_audit' rubric rules:\n"
            "- Reward code-operable audit questions that target the hidden final claim without directly restating or closely paraphrasing it.\n"
            "- Apply the normal non-leakage standard: penalize answer direction, final-claim wording, claimed winner, trend direction, or result-shape leakage.\n"
            "- Penalize questions that cannot be advanced by concrete code operations on selected figure/table data, transcribed values, labels, categories, or digitized plot data.\n"
            "- Penalize code/search work that is merely incidental to the selected references and not necessary for deciding the focal claim.\n"
            "- Reward stems that ask one main question clearly and concisely while leaving most execution detail to code_execution_contract.\n"
            "- Reward stems that avoid naming implementation tools or package names; do not require tool names in the question.\n"
            "- Penalize checklist-style stems that dump too many diagnostics, steps, or clauses into the question itself.\n"
            "- Penalize question stems that explicitly name packages, APIs, or providers such as pandas, numpy, scipy, RDKit, Biopython, astropy, pymatgen, PubChem, ChEMBL, UniProt, or Serper.\n"
            "- Penalize questions that omit the central audit target implied by code_execution_contract.\n"
        )
    user = build_question_rubric_prompt(
        doc,
        gold_derivation,
        figure_ids,
        planner_payload,
        question_payload,
        discipline=resolved_discipline,
    )
    user = _append_code_audit_contract(user, doc)
    fallback_dimensions = {
        "anchor_coverage": {"raw_score": 0, "max_score": 1, "normalized_score": 0.0, "weight": QUESTION_RUBRIC_DIMENSION_WEIGHTS["anchor_coverage"]},
        "anchor_localization": {"raw_score": 0, "max_score": 1, "normalized_score": 0.0, "weight": QUESTION_RUBRIC_DIMENSION_WEIGHTS["anchor_localization"]},
        "evidence_path_coverage": {"raw_score": 0, "max_score": 1, "normalized_score": 0.0, "weight": QUESTION_RUBRIC_DIMENSION_WEIGHTS["evidence_path_coverage"]},
        "reasoning_dependency": {"raw_score": 0, "max_score": 1, "normalized_score": 0.0, "weight": QUESTION_RUBRIC_DIMENSION_WEIGHTS["reasoning_dependency"]},
        "target_specificity": {"raw_score": 0, "max_score": 1, "normalized_score": 0.0, "weight": QUESTION_RUBRIC_DIMENSION_WEIGHTS["target_specificity"]},
        "stem_naturalness": {"raw_score": 0, "max_score": 1, "normalized_score": 0.0, "weight": QUESTION_RUBRIC_DIMENSION_WEIGHTS["stem_naturalness"]},
        "non_leakage": {"raw_score": 0, "max_score": 1, "normalized_score": 0.0, "weight": QUESTION_RUBRIC_DIMENSION_WEIGHTS["non_leakage"]},
        "answer_shaping": {"raw_score": 0, "max_score": 1, "normalized_score": 0.0, "weight": QUESTION_RUBRIC_DIMENSION_WEIGHTS["answer_shaping"]},
    }
    fallback = {
        "dimensions": fallback_dimensions,
        "overall_score": 0,
        "rewrite_recommended": True,
        "summary": "Fallback rubric used because semantic question scoring was unavailable.",
        "issues": [
            {
                "dimension": "evidence_path_coverage",
                "severity": "high",
                "reason": "Semantic rubric scoring was unavailable, so coverage and reasoning quality could not be verified.",
                "fix": "Rewrite with explicit selected anchors, a clear target, and non-leaky multistep reasoning demand.",
            }
        ],
    }
    return _generate_structured_json_with_retry(
        llm,
        MULTIHOP_QA_QUESTION_RUBRIC_JSON_SCHEMA,
        [
            SystemMessage(content=rubric_system),
            HumanMessage(content=user),
        ],
        validator=_question_rubric_output_valid,
        structured_agent="scimmr.construction.multihop_question_rubric_structured",
        text_agent="scimmr.construction.multihop_question_rubric",
        required_fields_hint=(
            "dimensions.anchor_coverage, dimensions.anchor_localization, "
            "dimensions.evidence_path_coverage, dimensions.reasoning_dependency, "
            "dimensions.target_specificity, dimensions.stem_naturalness, "
            "dimensions.non_leakage, dimensions.answer_shaping, overall_score, "
            "rewrite_recommended, summary, issues"
        ),
        fallback=fallback,
    )


def generate_standard_answer_with_llm(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
    question_payload: dict[str, Any],
    *,
    discipline: str,
    model: str | None = None,
    temperature: float = 0.2,
) -> dict[str, Any]:
    canonical_trajectory = gold_derivation.get("preferred_claim_trajectory") or {}
    canonical_execution_plan = gold_derivation.get("preferred_claim_execution_plan") or {}
    min_reference_count = 2
    llm = build_llm(model or TEXT_MODEL, temperature)
    resolved_discipline = resolve_discipline(discipline)
    standard_system = get_qa_prompt_bundle(resolved_discipline)["_STANDARD_TRAJECTORY_SYSTEM"]
    if _is_code_audit_doc(doc):
        standard_system = (
            standard_system
            + "\n\nAdditional qa_mode='code_audit' standard-answer requirements:\n"
            "- Include the concrete code-analysis plan needed to answer the question, following code_execution_contract, as a supporting step for the focal/final claim.\n"
            "- If code_execution_contract.science_tool_execution_artifact_summary is present, explicitly use its frozen tool inputs, operations, and output summary to establish the tool-dependent intermediate conclusion; then use bridge_to_claim to state how that intermediate conclusion supports, qualifies, or fails to support the focal claim.\n"
            "- Use all selected references in the claim-level answer; do not answer only the local code subtask.\n"
            "- State whether the reported claim or pattern should be treated as code-checked, partially checked, or not established unless the requested operations support it.\n"
            "- Avoid substituting mechanism-only speculation or literature summary for the requested local code operation."
        )
    user = build_standard_trajectory_prompt(
        doc,
        gold_derivation,
        figure_ids,
        question_payload,
        discipline=resolved_discipline,
    )
    user = _append_code_audit_contract(user, doc)
    payload = _generate_structured_json_with_retry(
        llm,
        MULTIHOP_QA_STANDARD_JSON_SCHEMA,
        [
            SystemMessage(content=standard_system),
            HumanMessage(content=user),
        ],
        validator=lambda data: _standard_output_valid(
            data,
            figure_ids,
            canonical_trajectory,
            canonical_execution_plan,
            min_reference_count=min_reference_count,
        ),
        structured_agent="scimmr.construction.multihop_standard_structured",
        text_agent="scimmr.construction.multihop_standard",
        required_fields_hint=(
            "preferred_claim_id, answer, reasoning_outline, involved_reference_ids, "
            "required_intermediate_node_ids, dependency_pairs, trajectory_steps"
        ),
        fallback=_fallback_standard_payload(gold_derivation, figure_ids),
    )
    return normalize_reference_mentions_in_data(payload, build_question_reference_aliases(doc, figure_ids))


__all__ = [
    "evaluate_question_rubric_with_llm",
    "generate_question_planner_with_llm",
    "generate_question_with_llm",
    "rewrite_question_with_llm",
    "generate_standard_answer_with_llm",
]
