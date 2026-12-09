"""Question-time local aliases for figure/table references."""

from __future__ import annotations

from copy import deepcopy
import re
from typing import Any

from scimmr.construction.shared.reference_nodes import reference_citation_label

_REFERENCE_LABEL_RE = re.compile(r"^(figure|fig\.?|table)\s*([0-9]+)([a-z]?)$", re.IGNORECASE)


def build_question_reference_aliases(
    doc: dict[str, Any],
    reference_ids: list[str],
) -> list[dict[str, str]]:
    nodes = {
        str(node.get("id") or "").strip(): node
        for node in doc.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "").strip()
    }
    figure_index = 0
    table_index = 0
    aliases: list[dict[str, str]] = []
    for reference_id in reference_ids:
        node = nodes.get(str(reference_id))
        if not isinstance(node, dict):
            continue
        reference_type = str(node.get("type") or "").strip().lower()
        if reference_type == "figure_ref":
            figure_index += 1
            alias_label = f"Figure {figure_index}"
            paper_label = reference_citation_label(node)
        elif reference_type == "table_ref":
            table_index += 1
            alias_label = f"Table {table_index}"
            paper_label = reference_citation_label(node)
        else:
            continue
        aliases.append(
            {
                "reference_id": str(reference_id),
                "reference_type": reference_type,
                "paper_label": paper_label,
                "question_alias_label": alias_label,
            }
        )
    return aliases


def filter_reference_aliases(
    reference_aliases: list[dict[str, str]],
    reference_ids: list[str],
) -> list[dict[str, str]]:
    allow = {str(reference_id) for reference_id in reference_ids}
    return [
        dict(alias)
        for alias in reference_aliases
        if str(alias.get("reference_id") or "") in allow
    ]


def prompt_reference_aliases(reference_aliases: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return aliases as they should appear to LLMs: only task-local numbering."""

    rows: list[dict[str, str]] = []
    for alias in reference_aliases:
        if not isinstance(alias, dict):
            continue
        alias_label = str(alias.get("question_alias_label") or "").strip()
        rows.append(
            {
                "reference_id": str(alias.get("reference_id") or "").strip(),
                "reference_type": str(alias.get("reference_type") or "").strip(),
                "paper_label": alias_label,
                "question_alias_label": alias_label,
            }
        )
    return rows


def normalize_reference_mentions(
    text: str,
    reference_aliases: list[dict[str, str]],
) -> str:
    out = str(text or "")
    protected_aliases: list[tuple[str, str]] = []
    if not _contains_unambiguous_paper_mention(out, reference_aliases):
        for idx, alias in enumerate(
            sorted(
                reference_aliases,
                key=lambda item: len(str(item.get("question_alias_label") or "")),
                reverse=True,
            )
        ):
            alias_label = str(alias.get("question_alias_label") or "").strip()
            alias_pattern = _reference_mention_pattern_from_label(alias_label)
            if not alias_label or alias_pattern is None:
                continue
            token = f"__FIGURE_REASONING_PIPELINE_ALIAS_{idx}__"
            out = alias_pattern.sub(lambda match: f"{token}{match.group('suffix') or ''}", out)
            protected_aliases.append((token, alias_label))
    for alias in sorted(
        reference_aliases,
        key=lambda item: len(str(item.get("paper_label") or "")),
        reverse=True,
    ):
        alias_label = str(alias.get("question_alias_label") or "").strip()
        pattern = _reference_mention_pattern(alias)
        if not alias_label or pattern is None:
            continue
        out = pattern.sub(lambda match: f"{alias_label}{match.group('suffix') or ''}", out)
    for token, alias_label in protected_aliases:
        out = out.replace(token, alias_label)
    return out


def normalize_reference_mentions_in_data(
    value: Any,
    reference_aliases: list[dict[str, str]],
) -> Any:
    """Recursively normalize raw figure/table mentions inside prompt-facing payloads."""

    if not reference_aliases:
        return deepcopy(value)
    if isinstance(value, str):
        return normalize_reference_mentions(value, reference_aliases)
    if isinstance(value, list):
        return [normalize_reference_mentions_in_data(item, reference_aliases) for item in value]
    if isinstance(value, dict):
        return {
            key: normalize_reference_mentions_in_data(item, reference_aliases)
            for key, item in value.items()
        }
    return deepcopy(value)


def normalize_source_reference_mentions(
    text: str,
    reference_aliases: list[dict[str, str]],
) -> str:
    """Normalize source data before prompts, without preserving paper-number collisions."""

    out = str(text or "")
    for alias in sorted(
        reference_aliases,
        key=lambda item: len(str(item.get("paper_label") or "")),
        reverse=True,
    ):
        alias_label = str(alias.get("question_alias_label") or "").strip()
        pattern = _reference_mention_pattern(alias)
        if not alias_label or pattern is None:
            continue
        out = pattern.sub(lambda match: f"{alias_label}{match.group('suffix') or ''}", out)
    return out


def normalize_source_reference_mentions_in_data(
    value: Any,
    reference_aliases: list[dict[str, str]],
) -> Any:
    """Recursively normalize program/source payloads before exposing them to LLMs."""

    if not reference_aliases:
        return deepcopy(value)
    if isinstance(value, str):
        return normalize_source_reference_mentions(value, reference_aliases)
    if isinstance(value, list):
        return [normalize_source_reference_mentions_in_data(item, reference_aliases) for item in value]
    if isinstance(value, dict):
        return {
            key: normalize_source_reference_mentions_in_data(item, reference_aliases)
            for key, item in value.items()
        }
    return deepcopy(value)


def _reference_mention_pattern(alias: dict[str, str]) -> re.Pattern[str] | None:
    parsed = _parse_reference_label(str(alias.get("paper_label") or ""))
    if parsed is None:
        return None
    return _reference_mention_pattern_from_parts(*parsed)


def _reference_mention_pattern_from_label(label: str) -> re.Pattern[str] | None:
    parsed = _parse_reference_label(label)
    if parsed is None:
        return None
    return _reference_mention_pattern_from_parts(*parsed)


def _reference_mention_pattern_from_parts(kind: str, number: str) -> re.Pattern[str]:
    prefix = r"(?:Figure\s+|Fig\.?\s+)" if kind == "figure" else r"Table\s+"
    return re.compile(
        rf"\b{prefix}\s*{re.escape(number)}(?P<suffix>[A-Za-z]?)\b",
        re.IGNORECASE,
    )


def _contains_unambiguous_paper_mention(text: str, reference_aliases: list[dict[str, str]]) -> bool:
    alias_labels = {
        str(alias.get("question_alias_label") or "").strip().lower()
        for alias in reference_aliases
        if str(alias.get("question_alias_label") or "").strip()
    }
    for alias in reference_aliases:
        paper_label = str(alias.get("paper_label") or "").strip()
        alias_label = str(alias.get("question_alias_label") or "").strip()
        if not paper_label or paper_label == alias_label:
            continue
        if paper_label.lower() in alias_labels:
            continue
        pattern = _reference_mention_pattern(alias)
        if pattern and pattern.search(text):
            return True
    return False


def _parse_reference_label(label: str) -> tuple[str, str] | None:
    normalized = re.sub(r"\s+", " ", str(label or "").strip())
    match = _REFERENCE_LABEL_RE.match(normalized)
    if not match:
        return None
    kind = "figure" if match.group(1).lower().startswith("fig") else "table"
    return kind, match.group(2)


__all__ = [
    "build_question_reference_aliases",
    "filter_reference_aliases",
    "normalize_reference_mentions",
    "normalize_reference_mentions_in_data",
    "normalize_source_reference_mentions",
    "normalize_source_reference_mentions_in_data",
    "prompt_reference_aliases",
]
