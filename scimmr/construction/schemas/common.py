"""Shared schema fragments for structured outputs."""

from __future__ import annotations


def nullable_string_schema() -> dict:
    return {
        "type": ["string", "null"],
    }


def nullable_enum_schema(values: list[str]) -> dict:
    return {
        "type": ["string", "null"],
        "enum": [*values, None],
    }


def attributes_schema() -> dict:
    return {
        "type": "object",
        "description": "Optional structured attributes. Keep empty when not needed.",
        "additionalProperties": False,
        "properties": {
            "citation": nullable_string_schema(),
        },
        "required": ["citation"],
    }
