"""Reference-id assignment and per-reference context extraction."""

from __future__ import annotations

import re
from typing import Any

_EXTENDED_DATA_FIGURE_LABEL_RE = re.compile(
    r"\bextended\s+data\s+(?:figure|fig\.?)\s*([0-9]+[a-z]?)\b",
    re.IGNORECASE,
)
_EXTENDED_DATA_TABLE_LABEL_RE = re.compile(
    r"\bextended\s+data\s+table\s*([0-9]+[a-z]?)\b",
    re.IGNORECASE,
)
_SUPPLEMENTARY_FIGURE_LABEL_RE = re.compile(
    r"\bsupplementary\s+(?:figure|fig\.?)\s*(s?[0-9]+[a-z]?)\b",
    re.IGNORECASE,
)
_SUPPLEMENTARY_SHORT_FIGURE_LABEL_RE = re.compile(r"\b(?:figure|fig\.?)\s*(s[0-9]+[a-z]?)\b", re.IGNORECASE)
_FIGURE_LABEL_RE = re.compile(r"\b(?:figure|fig\.?)\s*([0-9]+[a-z]?)\b", re.IGNORECASE)
_TABLE_LABEL_RE = re.compile(r"\btable\s*([0-9]+[a-z]?)\b", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_RESULT_HINT_RE = re.compile(
    r"\b("
    r"outperform\w*|improv\w*|better|best|worse|worst|higher|lower|increase\w*|decrease\w*|"
    r"gain\w*|drop\w*|boost\w*|reduc\w*|achiev\w*|surpass\w*|exceed\w*|state[- ]of[- ]the[- ]art|"
    r"significant\w*|wins?|beats?|lead\w*|lags?|advantage|superior|inferior|more accurate|less accurate|"
    r"more robust|less robust|faster|slower|stronger|weaker"
    r")\b",
    re.IGNORECASE,
)
_OBSERVATION_HINT_RE = re.compile(
    r"\b("
    r"show\w*|illustrat\w*|reveal\w*|indicat\w*|suggest\w*|demonstrat\w*|highlight\w*|"
    r"observe\w*|find\w*|reflect\w*|capture\w*|characteriz\w*|analy(?:s|z)\w*|limit(?:s|ation)?|"
    r"saturat\w*|plateau\w*|separat\w*|gap|margin|cluster\w*|bottleneck|effect\w*"
    r")\b",
    re.IGNORECASE,
)
_SETUP_HINT_RE = re.compile(
    r"\b("
    r"dataset|datasets|benchmark|benchmarks|task|tasks|setting|settings|protocol|metric|metrics|"
    r"split|splits|train(?:ing)?|test|validation|evaluation|evaluate|compared?|comparison|baseline|"
    r"baselines|method|methods|variant|variants|condition|conditions|ablation|architecture|architectures|"
    r"prompt|prompts|shot|shots|zero-shot|few-shot|held-out|seed|seeds|temperature|hyperparameter|"
    r"corpus|corpora|data|sample|samples|episode|episodes|environment|environments|"
    r"score|accuracy|f1|precision|recall|pass rate|reward|latency"
    r")\b",
    re.IGNORECASE,
)


def assign_reference_ids(references: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach stable sequential ref ids ordered by doc occurrence."""
    ordered = sorted(
        [dict(row) for row in references if isinstance(row, dict)],
        key=lambda row: (int(row.get("doc_order") or 10**9), str(row.get("candidate_id") or "")),
    )
    assigned: list[dict[str, Any]] = []
    for index, row in enumerate(ordered, start=1):
        row["reference_id"] = f"ref_{index:03d}"
        assigned.append(row)
    return assigned


def build_reference_context_cards(
    references: list[dict[str, Any]],
    body_text: str,
) -> list[dict[str, Any]]:
    """Extract per-reference introduction cards without result summaries."""
    cards: list[dict[str, Any]] = []
    for row in references:
        if not isinstance(row, dict):
            continue
        ref_type = str(row.get("ref_type") or "").strip().lower()
        if ref_type not in {"figure_ref", "table_ref"}:
            continue
        paper_label = str(row.get("citation_hint") or row.get("paper_label") or "").strip()
        caption_text = str(row.get("caption_text") or row.get("caption_or_footnote") or "").strip()
        mention_units = _body_mention_units(body_text, paper_label, ref_type=ref_type)
        introduction = sanitize_reference_introduction(
            " ".join([caption_text, *mention_units]).strip(),
        )
        cards.append(
            {
                "reference_id": str(row.get("reference_id") or "").strip(),
                "ref_type": ref_type,
                "paper_label": paper_label or None,
                "media_basenames": _media_values(row, "source_media_paths"),
                "media_paths": _media_values(row, "source_media_paths", "media_path"),
                "caption_text": caption_text or None,
                "nearby_body_mentions": mention_units,
                "introduction": introduction,
                "note": row.get("note"),
            }
        )
    return cards


def filter_reference_inventory(
    references: list[dict[str, Any]],
    selected_reference_ids: list[str],
) -> list[dict[str, Any]]:
    selected = {str(reference_id).strip() for reference_id in selected_reference_ids if str(reference_id).strip()}
    return [
        dict(row)
        for row in references
        if isinstance(row, dict) and str(row.get("reference_id") or "").strip() in selected
    ]


def hydrate_reference_context_on_nodes(
    doc: dict[str, Any],
    reference_context_cards: list[dict[str, Any]],
) -> dict[str, Any]:
    by_reference_id = {
        str(card.get("reference_id") or "").strip(): card
        for card in reference_context_cards
        if isinstance(card, dict) and str(card.get("reference_id") or "").strip()
    }
    patched_nodes: list[dict[str, Any]] = []
    for node in doc.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        patch = dict(node)
        node_id = str(patch.get("id") or "").strip()
        card = by_reference_id.get(node_id)
        if card:
            intro = str(card.get("introduction") or "").strip()
            patch["introduction"] = intro or None
        else:
            patch.setdefault("introduction", None)
        patched_nodes.append(patch)
    return {
        **doc,
        "nodes": patched_nodes,
    }


def _reference_label_slug(label: str, *, ref_type: str) -> str:
    raw = str(label or "")
    if ref_type == "figure_ref":
        for pattern in (
            _EXTENDED_DATA_FIGURE_LABEL_RE,
            _SUPPLEMENTARY_FIGURE_LABEL_RE,
            _SUPPLEMENTARY_SHORT_FIGURE_LABEL_RE,
            _FIGURE_LABEL_RE,
        ):
            match = pattern.search(raw)
            if match:
                return re.sub(r"[^a-z0-9]+", "_", match.group(1).strip().lower()).strip("_")
        return ""
    match = _EXTENDED_DATA_TABLE_LABEL_RE.search(raw)
    if match:
        return re.sub(r"[^a-z0-9]+", "_", match.group(1).strip().lower()).strip("_")
    match = _TABLE_LABEL_RE.search(raw)
    if not match:
        return ""
    return re.sub(r"[^a-z0-9]+", "_", match.group(1).strip().lower()).strip("_")


def _split_text_units(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return []
    units: list[str] = []
    for raw in _SENTENCE_SPLIT_RE.split(cleaned):
        unit = _strip_reference_lead(raw)
        if unit and unit not in units:
            units.append(unit)
    return units


def _strip_reference_lead(text: str) -> str:
    value = str(text or "").strip()
    value = re.sub(
        r"^(?:extended\s+data\s+(?:figure|fig\.?|table)|supplementary\s+(?:figure|fig\.?)|figure|fig\.?|table)\s*(?:s)?[0-9]+[a-z]?\s*[:.\-]\s*",
        "",
        value,
        flags=re.IGNORECASE,
    )
    return value.strip(" ;,")


def _body_mention_units(body_text: str, paper_label: str, *, ref_type: str) -> list[str]:
    if not body_text or not paper_label:
        return []
    pattern = _reference_mention_pattern(paper_label, ref_type=ref_type)
    if pattern is None:
        return []
    sentences = _split_text_units(body_text)
    matches: list[str] = []
    for idx, sentence in enumerate(sentences):
        if not pattern.search(sentence):
            continue
        window = sentences[max(0, idx - 1): min(len(sentences), idx + 2)]
        for item in window:
            unit = _strip_reference_lead(item)
            if unit and unit not in matches:
                matches.append(unit)
    return matches[:6]


def _reference_mention_pattern(label: str, *, ref_type: str) -> re.Pattern[str] | None:
    slug = _reference_label_slug(label, ref_type=ref_type)
    if not slug:
        return None
    if ref_type == "figure_ref":
        prefix = r"(?:Extended\s+Data\s+(?:Figure|Fig\.?)|Supplementary\s+(?:Figure|Fig\.?)|Figure|Fig\.?)"
    elif _EXTENDED_DATA_TABLE_LABEL_RE.search(str(label or "")):
        prefix = r"Extended\s+Data\s+Table"
    else:
        prefix = r"Table"
    return re.compile(rf"\b{prefix}\s*{re.escape(slug)}[A-Za-z]?\b", re.IGNORECASE)


def _looks_like_result(text: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return False
    if _RESULT_HINT_RE.search(value):
        return True
    return bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:%|x)\b", value))


def _looks_like_observation(text: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return False
    return bool(_OBSERVATION_HINT_RE.search(value))


def _looks_like_neutral_setup(text: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return False
    if _looks_like_result(value) or _looks_like_observation(value):
        return False
    return _looks_like_setup(value)


def _looks_like_setup(text: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return False
    return bool(_SETUP_HINT_RE.search(value))


def sanitize_reference_introduction(text: str, *, max_units: int = 3) -> str | None:
    units = _split_text_units(text)
    if not units:
        return None
    neutral_units = [unit for unit in units if _looks_like_neutral_setup(unit)]
    setup_first = [unit for unit in neutral_units if _looks_like_setup(unit)]
    return _join_units([*setup_first, *neutral_units], max_units=max_units)


def _join_units(units: list[str], *, max_units: int) -> str | None:
    deduped: list[str] = []
    for unit in units:
        cleaned = str(unit or "").strip()
        if not cleaned or cleaned in deduped:
            continue
        deduped.append(cleaned)
        if len(deduped) >= max_units:
            break
    if not deduped:
        return None
    return " ".join(deduped)


def _media_values(row: dict[str, Any], *keys: str) -> list[str]:
    out: list[str] = []
    for key in keys:
        values = row.get(key)
        if isinstance(values, list):
            out.extend(str(value).strip() for value in values if str(value).strip())
        elif isinstance(values, str) and values.strip():
            out.append(values.strip())
    return out


__all__ = [
    "assign_reference_ids",
    "build_reference_context_cards",
    "filter_reference_inventory",
    "hydrate_reference_context_on_nodes",
    "sanitize_reference_introduction",
]
