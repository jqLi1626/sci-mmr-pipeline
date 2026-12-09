"""Discipline names and prompt-profile mappings."""

from __future__ import annotations

SUPPORTED_DISCIPLINES = ("biology", "chemistry", "computer", "physics", "test")

PROMPT_PROFILE_BY_DISCIPLINE = {
    "biology": "biology",
    "chemistry": "chemistry",
    "computer": "computer",
    "physics": "physics",
    "test": "biology",
}

SUPPORTED_PROMPT_PROFILES = tuple(sorted(set(PROMPT_PROFILE_BY_DISCIPLINE.values())))
