"""Discipline-specific prompt bundles."""

from scimmr.construction.prompts.registry import (
    get_graph_prompt_bundle,
    get_qa_prompt_bundle,
    resolve_discipline,
    resolve_prompt_profile,
)

__all__ = [
    "get_graph_prompt_bundle",
    "get_qa_prompt_bundle",
    "resolve_discipline",
    "resolve_prompt_profile",
]

