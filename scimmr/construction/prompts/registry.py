"""Prompt bundle registry keyed by discipline."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any

from scimmr.construction.prompts.disciplines import (
    PROMPT_PROFILE_BY_DISCIPLINE,
    SUPPORTED_DISCIPLINES,
)


def resolve_discipline(discipline: str) -> str:
    cleaned = str(discipline or "").strip().lower()
    if cleaned not in SUPPORTED_DISCIPLINES:
        supported = ", ".join(SUPPORTED_DISCIPLINES)
        raise ValueError(f"unsupported discipline {discipline!r}; expected one of: {supported}")
    return cleaned


def resolve_prompt_profile(discipline: str) -> str:
    resolved = resolve_discipline(discipline)
    return PROMPT_PROFILE_BY_DISCIPLINE[resolved]


def _load_prompt_module(prompt_profile: str, module_name: str) -> ModuleType:
    return import_module(f"scimmr.construction.prompts.{prompt_profile}.{module_name}")


def _module_bundle(module: ModuleType) -> dict[str, Any]:
    return {
        name: getattr(module, name)
        for name in dir(module)
        if not name.startswith("__")
    }


def get_graph_prompt_bundle(discipline: str) -> dict[str, Any]:
    prompt_profile = resolve_prompt_profile(discipline)
    return _module_bundle(_load_prompt_module(prompt_profile, "graph"))


def get_qa_prompt_bundle(discipline: str) -> dict[str, Any]:
    prompt_profile = resolve_prompt_profile(discipline)
    return _module_bundle(_load_prompt_module(prompt_profile, "qa"))

