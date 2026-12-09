"""Thin graph-prompt dispatch layer keyed by discipline."""

from __future__ import annotations

from typing import Any

from scimmr.construction.prompts.registry import get_graph_prompt_bundle, resolve_discipline

_DEFAULT_DISCIPLINE = "biology"
_SYSTEM_PROMPT_NAMES = {
    "ARGUMENT_KG_SYSTEM",
    "ARGUMENT_REPAIR_SYSTEM",
    "REFERENCE_CONTEXT_SYSTEM",
    "REFERENCE_LINK_BATCH_SYSTEM",
    "REFERENCE_LINK_VISUAL_REVIEW_SYSTEM",
    "REFERENCE_EVIDENCE_VISUAL_REWRITE_SYSTEM",
}


def _bundle(discipline: str | None = None) -> dict[str, Any]:
    return get_graph_prompt_bundle(resolve_discipline(discipline or _DEFAULT_DISCIPLINE))


def _dispatch(name: str, *args: Any, discipline: str | None = None, **kwargs: Any) -> Any:
    return _bundle(discipline)[name](*args, **kwargs)


def __getattr__(name: str) -> Any:
    if name in _SYSTEM_PROMPT_NAMES:
        return _bundle()[name]
    raise AttributeError(name)


def build_argument_user_prompt(
    *,
    article_id: str,
    body_text: str,
    reference_inventory_lines: str,
    discipline: str | None = None,
) -> str:
    return _dispatch(
        "build_argument_user_prompt",
        article_id=article_id,
        body_text=body_text,
        reference_inventory_lines=reference_inventory_lines,
        discipline=discipline,
    )


def build_argument_repair_user_prompt(
    *,
    article_id: str,
    body_text: str,
    nodes: list[dict],
    edges: list[dict],
    invalid_edges: list[dict],
    discipline: str | None = None,
) -> str:
    return _dispatch(
        "build_argument_repair_user_prompt",
        article_id=article_id,
        body_text=body_text,
        nodes=nodes,
        edges=edges,
        invalid_edges=invalid_edges,
        discipline=discipline,
    )


def format_reference_inventory(
    references: list[dict[str, str]],
    *,
    max_entries: int = 200,
    discipline: str | None = None,
) -> str:
    return _dispatch(
        "format_reference_inventory",
        references,
        max_entries=max_entries,
        discipline=discipline,
    )


def build_reference_link_batch_user_prompt(
    *,
    graph_refs: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    discipline: str | None = None,
) -> str:
    return _dispatch(
        "build_reference_link_batch_user_prompt",
        graph_refs=graph_refs,
        candidate_rows=candidate_rows,
        discipline=discipline,
    )


def build_reference_link_visual_review_prompt(
    *,
    graph_ref: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
    discipline: str | None = None,
) -> str:
    return _dispatch(
        "build_reference_link_visual_review_prompt",
        graph_ref=graph_ref,
        candidate_rows=candidate_rows,
        discipline=discipline,
    )


def build_reference_context_user_prompt(
    *,
    article_id: str,
    body_text: str,
    reference_inventory_lines: str,
    discipline: str | None = None,
) -> str:
    return _dispatch(
        "build_reference_context_user_prompt",
        article_id=article_id,
        body_text=body_text,
        reference_inventory_lines=reference_inventory_lines,
        discipline=discipline,
    )


def build_reference_evidence_visual_rewrite_prompt(
    *,
    reference_node: dict[str, Any],
    evidence_rows: list[dict[str, Any]],
    discipline: str | None = None,
) -> str:
    return _dispatch(
        "build_reference_evidence_visual_rewrite_prompt",
        reference_node=reference_node,
        evidence_rows=evidence_rows,
        discipline=discipline,
    )


__all__ = [
    "ARGUMENT_KG_SYSTEM",
    "ARGUMENT_REPAIR_SYSTEM",
    "REFERENCE_CONTEXT_SYSTEM",
    "REFERENCE_LINK_BATCH_SYSTEM",
    "REFERENCE_LINK_VISUAL_REVIEW_SYSTEM",
    "REFERENCE_EVIDENCE_VISUAL_REWRITE_SYSTEM",
    "build_argument_repair_user_prompt",
    "build_argument_user_prompt",
    "build_reference_context_user_prompt",
    "build_reference_evidence_visual_rewrite_prompt",
    "build_reference_link_batch_user_prompt",
    "build_reference_link_visual_review_prompt",
    "format_reference_inventory",
]
