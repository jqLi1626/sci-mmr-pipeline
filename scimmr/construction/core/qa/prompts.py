"""Thin QA-prompt dispatch layer keyed by discipline."""

from __future__ import annotations

from typing import Any

from scimmr.construction.prompts.registry import get_qa_prompt_bundle, resolve_discipline

_DEFAULT_DISCIPLINE = "biology"


def _bundle(discipline: str | None = None) -> dict[str, Any]:
    return get_qa_prompt_bundle(resolve_discipline(discipline or _DEFAULT_DISCIPLINE))


def _dispatch(name: str, *args: Any, discipline: str | None = None, **kwargs: Any) -> Any:
    return _bundle(discipline)[name](*args, **kwargs)


def __getattr__(name: str) -> Any:
    if name in {
        "_EVIDENCE_DIALOGUE_SYSTEM",
        "_QUESTION_PLANNER_SYSTEM",
        "_QUESTION_REWRITE_SYSTEM",
        "_QUESTION_RUBRIC_SYSTEM",
        "_QUESTION_SYSTEM",
        "_STANDARD_TRAJECTORY_SYSTEM",
        "_TRANSITION_BRIDGE_SYSTEM",
        "_protected_claim_statements",
    }:
        return _bundle()[name]
    raise AttributeError(name)


def build_question_planner_prompt(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
    *,
    discipline: str | None = None,
) -> str:
    return _dispatch(
        "build_question_planner_prompt",
        doc,
        gold_derivation,
        figure_ids,
        discipline=discipline,
    )


def build_evidence_dialogue_prompt(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    evidence_step: dict[str, Any],
    *,
    sample_count: int,
    reference_aliases: list[dict[str, str]] | None = None,
    discipline: str | None = None,
) -> str:
    return _dispatch(
        "build_evidence_dialogue_prompt",
        doc,
        gold_derivation,
        evidence_step,
        sample_count=sample_count,
        reference_aliases=reference_aliases,
        discipline=discipline,
    )


def build_transition_bridge_prompt(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    claim_step: dict[str, Any],
    supporting_observation_dialogues: list[dict[str, Any]] | None = None,
    reference_aliases: list[dict[str, str]] | None = None,
    *,
    discipline: str | None = None,
) -> str:
    return _dispatch(
        "build_transition_bridge_prompt",
        doc,
        gold_derivation,
        claim_step,
        supporting_observation_dialogues=supporting_observation_dialogues,
        reference_aliases=reference_aliases,
        discipline=discipline,
    )


def build_question_prompt_from_planner(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
    planner_payload: dict[str, Any],
    *,
    discipline: str | None = None,
) -> str:
    return _dispatch(
        "build_question_prompt_from_planner",
        doc,
        gold_derivation,
        figure_ids,
        planner_payload,
        discipline=discipline,
    )


def build_question_rewrite_prompt(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
    planner_payload: dict[str, Any],
    original_question_payload: dict[str, Any],
    question_llm_rubric: dict[str, Any],
    rewrite_attempts: list[dict[str, Any]] | None = None,
    *,
    discipline: str | None = None,
) -> str:
    return _dispatch(
        "build_question_rewrite_prompt",
        doc,
        gold_derivation,
        figure_ids,
        planner_payload,
        original_question_payload,
        question_llm_rubric,
        rewrite_attempts,
        discipline=discipline,
    )


def build_question_rubric_prompt(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
    planner_payload: dict[str, Any],
    question_payload: dict[str, Any],
    *,
    discipline: str | None = None,
) -> str:
    return _dispatch(
        "build_question_rubric_prompt",
        doc,
        gold_derivation,
        figure_ids,
        planner_payload,
        question_payload,
        discipline=discipline,
    )


def build_standard_trajectory_prompt(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
    question_payload: dict[str, Any],
    *,
    discipline: str | None = None,
) -> str:
    return _dispatch(
        "build_standard_trajectory_prompt",
        doc,
        gold_derivation,
        figure_ids,
        question_payload,
        discipline=discipline,
    )


__all__ = [
    "_EVIDENCE_DIALOGUE_SYSTEM",
    "_QUESTION_PLANNER_SYSTEM",
    "_QUESTION_REWRITE_SYSTEM",
    "_QUESTION_RUBRIC_SYSTEM",
    "_QUESTION_SYSTEM",
    "_STANDARD_TRAJECTORY_SYSTEM",
    "_TRANSITION_BRIDGE_SYSTEM",
    "_protected_claim_statements",
    "build_evidence_dialogue_prompt",
    "build_question_planner_prompt",
    "build_question_prompt_from_planner",
    "build_question_rewrite_prompt",
    "build_question_rubric_prompt",
    "build_standard_trajectory_prompt",
    "build_transition_bridge_prompt",
]
