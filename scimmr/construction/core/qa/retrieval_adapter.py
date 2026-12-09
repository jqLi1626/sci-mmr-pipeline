"""Retrieve frozen external artifacts for code-aware QA candidates.

This module intentionally stays outside the default QA generation path. It
turns candidate-local entities into source-checked retrieval artifacts that can
later be supplied to code/science-tool execution or QA generation.
"""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
from functools import lru_cache
import html
import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import quote

import requests

from scimmr.construction.core.qa.subgraph import claim_witness, load_argument_graph, reference_ids_in_nodes
from scimmr.construction.shared.config import OPENAI_API_KEY  # noqa: F401  # ensures .env is loaded


@dataclass(frozen=True)
class RetrievalTarget:
    target_type: str
    query: str
    source_hint: str
    required_for: str
    extracted_from: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RetrievalResult:
    target: dict[str, Any]
    status: str
    source: str
    url: str = ""
    data: dict[str, Any] | list[Any] | str | None = None
    error: str = ""


_ICSD_RE = re.compile(r"\bICSD\s*(?:No\.?|#)?\s*[-–—:]?\s*(\d{3,})\b", re.IGNORECASE)
_PUBCHEM_CID_RE = re.compile(r"\b(?:PubChem\s*)?CID[:\s#-]*(\d{2,})\b", re.IGNORECASE)
_CHEMBL_RE = re.compile(r"\bCHEMBL\d+\b", re.IGNORECASE)
_INCHI_RE = re.compile(r"\bInChI=[A-Za-z0-9+./;(),=\\-]+")
_UNIPROT_RE = re.compile(r"\b(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9])\b")
_NCBI_RE = re.compile(r"\b(?:NP|XP|YP|NM|XM|NC|NZ|CP|GCF|GCA)_[0-9]+(?:\.[0-9]+)?\b")
_GSE_RE = re.compile(r"\bGSE[0-9]{3,}\b", re.IGNORECASE)
_SDSS_RE = re.compile(r"\bSDSS\s+J[0-9]{4,}[+-][0-9]{4,}\b", re.IGNORECASE)
_GAIA_RE = re.compile(r"\bGaia\s+(?:DR\d+\s+)?[Ss]ource\s*[:#]?\s*(\d{8,})\b", re.IGNORECASE)
_FORMULA_RE = re.compile(r"\b(?:[A-Z][a-z]?\d*){2,}\b")
_SCHEMA_CUE_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("chembl_id_column", "molecular_chemistry", re.compile(r"\bCHEMBL\s*ID\b", re.IGNORECASE)),
    ("pubchem_cid_column", "molecular_chemistry", re.compile(r"\bPubChem\s*CID\b", re.IGNORECASE)),
    ("inchi_column", "molecular_chemistry", re.compile(r"\bInChI\b", re.IGNORECASE)),
    ("uniprot_accession_column", "sequence_biology", re.compile(r"\bUniProt(?:\s+accession)?\b", re.IGNORECASE)),
    ("ncbi_accession_column", "sequence_biology", re.compile(r"\bNCBI(?:\s+accession)?\b", re.IGNORECASE)),
    ("geo_accession_column", "sequence_biology", re.compile(r"\bGEO(?:\s+accession)?\b", re.IGNORECASE)),
    ("icsd_code_column", "materials_chemistry", re.compile(r"\bICSD(?:\s+codes?|\s+No\.?)\b", re.IGNORECASE)),
    ("rruff_reference", "spectroscopy", re.compile(r"\bRRUFF\b", re.IGNORECASE)),
    ("raman_frequency_column", "spectroscopy", re.compile(r"\bRaman(?:-active)?\s+frequenc(?:y|ies)\b", re.IGNORECASE)),
    ("raman_intensity_column", "spectroscopy", re.compile(r"\bRaman\s+intensit(?:y|ies)\b", re.IGNORECASE)),
    (
        "spectrum_peak_table",
        "spectroscopy",
        re.compile(
            r"\b(?:raman|spectrum|spectra|spectral)\b.{0,80}\b(?:wavenumber|peak(?:\s+position)?|intensit(?:y|ies)|cm[-−]1)\b"
            r"|\b(?:wavenumber|peak(?:\s+position)?|intensit(?:y|ies)|cm[-−]1)\b.{0,80}\b(?:raman|spectrum|spectra|spectral)\b",
            re.IGNORECASE,
        ),
    ),
    ("sdss_identifier_column", "astronomy", re.compile(r"\bSDSS\b", re.IGNORECASE)),
    ("gaia_source_column", "astronomy", re.compile(r"\bGaia\s+source\b", re.IGNORECASE)),
)
_SOURCE_TEXT_FILENAMES: tuple[str, ...] = ("content_list_v2.json", "model.json", "middle.json", "full.md")
_ELEMENT_SYMBOLS = frozenset(
    {
        "H",
        "He",
        "Li",
        "Be",
        "B",
        "C",
        "N",
        "O",
        "F",
        "Ne",
        "Na",
        "Mg",
        "Al",
        "Si",
        "P",
        "S",
        "Cl",
        "Ar",
        "K",
        "Ca",
        "Sc",
        "Ti",
        "V",
        "Cr",
        "Mn",
        "Fe",
        "Co",
        "Ni",
        "Cu",
        "Zn",
        "Ga",
        "Ge",
        "As",
        "Se",
        "Br",
        "Kr",
        "Rb",
        "Sr",
        "Y",
        "Zr",
        "Nb",
        "Mo",
        "Tc",
        "Ru",
        "Rh",
        "Pd",
        "Ag",
        "Cd",
        "In",
        "Sn",
        "Sb",
        "Te",
        "I",
        "Xe",
        "Cs",
        "Ba",
        "La",
        "Ce",
        "Pr",
        "Nd",
        "Pm",
        "Sm",
        "Eu",
        "Gd",
        "Tb",
        "Dy",
        "Ho",
        "Er",
        "Tm",
        "Yb",
        "Lu",
        "Hf",
        "Ta",
        "W",
        "Re",
        "Os",
        "Ir",
        "Pt",
        "Au",
        "Hg",
        "Tl",
        "Pb",
        "Bi",
        "Po",
        "At",
        "Rn",
        "Fr",
        "Ra",
        "Ac",
        "Th",
        "Pa",
        "U",
        "Np",
        "Pu",
        "Am",
        "Cm",
        "Bk",
        "Cf",
        "Es",
        "Fm",
        "Md",
        "No",
        "Lr",
        "Rf",
        "Db",
        "Sg",
        "Bh",
        "Hs",
        "Mt",
        "Ds",
        "Rg",
        "Cn",
        "Nh",
        "Fl",
        "Mc",
        "Lv",
        "Ts",
        "Og",
    }
)
_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_RRUFF_BASE_URL = "https://www.rruff.net"
_RRUFF_DATASET_ID = 738
_RRUFF_FORMULA_FIELD_ID = "7056"
_RRUFF_ID_FIELD_ID = "7069"
_RRUFF_HEADERS = {
    "User-Agent": "figure-reasoning-pipeline/rruff-resolver",
    "X-Requested-With": "XMLHttpRequest",
}
_STRONG_FORMULA_CONTEXT_TERMS = (
    "rruff",
    "icsd",
    "raman",
    "spectrum",
    "spectra",
    "spectral",
    "peak",
    "wavenumber",
    "cm-1",
    "cm−1",
)


def _looks_like_material_formula(text: str, match: re.Match[str]) -> bool:
    value = match.group(0)
    prev_char = text[match.start() - 1] if match.start() > 0 else ""
    next_char = text[match.end()] if match.end() < len(text) else ""
    tokens = _FORMULA_TOKEN_RE.findall(value)
    if not tokens or "".join(symbol + count for symbol, count in tokens) != value:
        return False
    if any(symbol not in _ELEMENT_SYMBOLS for symbol, _ in tokens):
        return False
    if any(count == "0" for _, count in tokens):
        return False
    if prev_char in {"[", "-", "–", "—", "\u00ad"} or next_char == ":":
        return False
    before = text[max(0, match.start() - 32) : match.start()].lower()
    if re.search(r"(?:fig\.?|figure|table|panel|supplementary|supp\.?)\s*$", before):
        return False
    if "anti" in before[-12:] or "protein" in before[-24:]:
        return False
    has_two_letter_element = any(len(symbol) == 2 for symbol, _ in tokens)
    explicit_count_groups = sum(1 for _, count in tokens if count)
    return has_two_letter_element or explicit_count_groups >= 2


def _has_strong_formula_context(text: str) -> bool:
    lowered = _normalized_source_text(text).lower()
    return any(term in lowered for term in _STRONG_FORMULA_CONTEXT_TERMS)


def _clean_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _normalized_source_text(text: Any) -> str:
    cleaned = html.unescape(str(text or ""))
    cleaned = cleaned.replace("\u202f", " ").replace("\u2002", " ").replace("\u2009", " ").replace("\u00a0", " ")
    return _clean_text(cleaned)


@lru_cache(maxsize=256)
def _load_normalized_text_file(path_str: str) -> str:
    path = Path(path_str)
    try:
        return _normalized_source_text(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return ""


@lru_cache(maxsize=128)
def _manual_reference_entries(article_dir_str: str) -> dict[str, dict[str, Any]]:
    path = Path(article_dir_str) / "manual_reference_candidates" / "manual_reference_candidates.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    entries: dict[str, dict[str, Any]] = {}
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict) and str(item.get("candidate_id") or ""):
                entries[str(item["candidate_id"])] = item
    return entries


def _node_text(node: dict[str, Any]) -> str:
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    parts = [
        node.get("id"),
        node.get("type"),
        node.get("label"),
        node.get("derived_statement"),
        node.get("visual_evidence_text"),
        node.get("caption_text"),
        node.get("introduction"),
        attrs.get("citation"),
    ]
    return _clean_text(" ".join(str(part or "") for part in parts))


def _nodes_by_id(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(node.get("id") or ""): node
        for node in doc.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "")
    }


def _dedupe_targets(targets: list[RetrievalTarget], *, max_targets: int) -> list[RetrievalTarget]:
    priority = {
        "pubchem_cid": 0,
        "inchi": 0,
        "uniprot_accession": 0,
        "rruff_raman_query": 1,
        "material_formula": 2,
        "icsd_number": 3,
        "chembl_id": 3,
        "ncbi_accession": 3,
        "geo_accession": 3,
        "sdss_object": 3,
        "gaia_source": 3,
        "general_web_search": 9,
    }
    out: list[RetrievalTarget] = []
    seen: set[tuple[str, str]] = set()
    for target in sorted(targets, key=lambda item: (priority.get(item.target_type, 5), item.target_type, item.query.lower())):
        key = (target.target_type, target.query.lower())
        if key in seen:
            continue
        out.append(target)
        seen.add(key)
        if len(out) >= max_targets:
            break
    return out


def _extract_formula_contexts(text: str, *, max_items: int = 8) -> list[str]:
    formulas: list[str] = []
    seen: set[str] = set()
    blocked = {
        "ICSD",
        "RRUFF",
        "PBE",
        "PBE0",
        "DFT",
        "IR",
        "JSON",
        "CSV",
        "API",
        "Raman",
        "Figure",
        "Table",
    }
    for match in _FORMULA_RE.finditer(text):
        value = match.group(0)
        if not _looks_like_material_formula(text, match):
            continue
        if value in blocked or len(value) < 3 or not re.search(r"\d", value):
            continue
        if value.lower() in seen:
            continue
        formulas.append(value)
        seen.add(value.lower())
        if len(formulas) >= max_items:
            break
    return formulas


def extract_science_tool_schema_cues_from_text(text: str, *, max_items: int = 12) -> list[str]:
    normalized = _normalized_source_text(text)
    hits: list[str] = []
    seen: set[str] = set()
    for cue_name, _, pattern in _SCHEMA_CUE_PATTERNS:
        if cue_name in seen:
            continue
        if pattern.search(normalized):
            hits.append(cue_name)
            seen.add(cue_name)
            if len(hits) >= max_items:
                break
    return hits


def science_tool_families_from_schema_cues(cues: list[str]) -> list[str]:
    families: list[str] = []
    seen: set[str] = set()
    family_by_cue = {cue_name: family for cue_name, family, _ in _SCHEMA_CUE_PATTERNS}
    for cue in cues:
        family = family_by_cue.get(str(cue or ""))
        if family and family not in seen:
            families.append(family)
            seen.add(family)
    return families


def extract_retrieval_targets_from_text(
    text: str,
    *,
    discipline: str = "",
    required_for: str = "",
    max_targets: int = 24,
) -> list[RetrievalTarget]:
    """Extract conservative retrieval targets from candidate-local text."""
    text = _clean_text(text)
    lowered = text.lower()
    targets: list[RetrievalTarget] = []

    for match in _PUBCHEM_CID_RE.finditer(text):
        targets.append(RetrievalTarget("pubchem_cid", match.group(1), "PubChem", required_for, ["regex:pubchem_cid"]))
    for match in _CHEMBL_RE.finditer(text):
        targets.append(RetrievalTarget("chembl_id", match.group(0).upper(), "ChEMBL", required_for, ["regex:chembl"]))
    for match in _INCHI_RE.finditer(text):
        targets.append(RetrievalTarget("inchi", match.group(0), "PubChem", required_for, ["regex:inchi"]))
    for match in _UNIPROT_RE.finditer(text):
        if "protein" in lowered or "uniprot" in lowered or "sequence" in lowered:
            targets.append(RetrievalTarget("uniprot_accession", match.group(0), "UniProt", required_for, ["regex:uniprot"]))
    for match in _NCBI_RE.finditer(text):
        accession = match.group(0)
        suffix = accession.split("_", 1)[1] if "_" in accession else ""
        if "." not in accession and len(suffix) < 5:
            continue
        targets.append(RetrievalTarget("ncbi_accession", accession, "NCBI", required_for, ["regex:ncbi"]))
    for match in _GSE_RE.finditer(text):
        targets.append(RetrievalTarget("geo_accession", match.group(0).upper(), "NCBI GEO", required_for, ["regex:geo"]))
    for match in _SDSS_RE.finditer(text):
        targets.append(RetrievalTarget("sdss_object", match.group(0), "SDSS", required_for, ["regex:sdss"]))
    for match in _GAIA_RE.finditer(text):
        targets.append(RetrievalTarget("gaia_source", match.group(1), "Gaia", required_for, ["regex:gaia"]))
    for match in _ICSD_RE.finditer(text):
        targets.append(RetrievalTarget("icsd_number", match.group(1), "ICSD/COD/Materials", required_for, ["regex:icsd"]))

    formula_contexts = _extract_formula_contexts(text)
    strong_formula_context = _has_strong_formula_context(text)
    if formula_contexts and strong_formula_context:
        for formula in formula_contexts:
            targets.append(RetrievalTarget("material_formula", formula, "RRUFF/COD/Materials", required_for, ["regex:formula"]))

    if formula_contexts and ("rruff" in lowered or "raman" in lowered):
        for formula in formula_contexts[:6]:
            targets.append(RetrievalTarget("rruff_raman_query", f"{formula} Raman RRUFF", "RRUFF", required_for, ["context:rruff"]))

    if not targets and required_for:
        targets.append(RetrievalTarget("general_web_search", required_for, "web_search", required_for, ["fallback:claim"]))
    return _dedupe_targets(targets, max_targets=max_targets)


def _manual_reference_article_dir_for_media_path(media_path: str) -> Path | None:
    path = Path(str(media_path or ""))
    if "manual_reference_candidates" not in path.parts:
        return None
    idx = path.parts.index("manual_reference_candidates")
    if idx <= 0:
        return None
    return Path(*path.parts[:idx])


def _reference_source_snippets(
    *,
    article_dir: Path,
    citation_hint: str,
    caption_text: str,
    max_chars: int,
) -> list[str]:
    needles = [_normalized_source_text(caption_text), _normalized_source_text(citation_hint)]
    needles = [needle for needle in needles if needle]
    if not needles:
        return []
    snippets: list[str] = []
    seen: set[str] = set()
    for filename in _SOURCE_TEXT_FILENAMES:
        source_path = article_dir / filename
        normalized = _load_normalized_text_file(str(source_path))
        if not normalized:
            continue
        for needle in needles:
            idx = normalized.find(needle)
            if idx < 0:
                continue
            start = max(0, idx - 400)
            end = min(len(normalized), idx + max_chars)
            snippet = normalized[start:end].strip()
            if snippet and snippet not in seen:
                snippets.append(snippet)
                seen.add(snippet)
            break
    return snippets


def reference_source_text_for_node(node: dict[str, Any], *, max_chars: int = 12000) -> str:
    media_path = str(node.get("media_path") or "")
    article_dir = _manual_reference_article_dir_for_media_path(media_path)
    if article_dir is None:
        return ""
    entry = _manual_reference_entries(str(article_dir)).get(Path(media_path).stem, {})
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    citation_hint = str(entry.get("citation_hint") or attrs.get("citation") or "")
    caption_text = str(entry.get("caption_text") or node.get("caption_text") or node.get("label") or "")
    snippets = _reference_source_snippets(
        article_dir=article_dir,
        citation_hint=citation_hint,
        caption_text=caption_text,
        max_chars=max_chars,
    )
    if not snippets:
        return ""
    return "\n".join(snippets)


def reference_source_text_for_nodes(nodes: list[dict[str, Any]], *, max_chars: int = 12000) -> str:
    pieces: list[str] = []
    seen: set[str] = set()
    for node in nodes:
        if not isinstance(node, dict):
            continue
        snippet = reference_source_text_for_node(node, max_chars=max_chars)
        if snippet and snippet not in seen:
            pieces.append(snippet)
            seen.add(snippet)
    return "\n".join(pieces)


def candidate_text_for_claim(doc: dict[str, Any], claim_id: str) -> tuple[str, list[str]]:
    witness = claim_witness(doc, claim_id)
    nodes = _nodes_by_id(doc)
    refs = reference_ids_in_nodes(doc, witness)
    text = "\n".join(_node_text(nodes[node_id]) for node_id in sorted(witness) if node_id in nodes)
    return text, refs


def gate_report_claim_ids(gate_report: dict[str, Any], *, accepted_only: bool = True) -> list[str]:
    claim_ids: list[str] = []
    seen: set[str] = set()
    for item in gate_report.get("reviews") or []:
        if not isinstance(item, dict):
            continue
        if accepted_only and not bool(item.get("gate_passed")):
            continue
        claim_id = _clean_text(item.get("claim_id"))
        if claim_id and claim_id not in seen:
            claim_ids.append(claim_id)
            seen.add(claim_id)
    return claim_ids


def _http_get_json(url: str, *, timeout: float) -> tuple[int, Any]:
    response = requests.get(url, timeout=timeout)
    try:
        data = response.json()
    except Exception:
        data = response.text[:2000]
    return response.status_code, data


def _serper_search(query: str, *, timeout: float, num: int = 5) -> RetrievalResult:
    api_key = os.getenv("SERPER_API_KEY", "").strip()
    target = asdict(RetrievalTarget("web_search", query, "Serper", query, ["adapter:serper"]))
    if not api_key:
        return RetrievalResult(target, "skipped", "Serper", error="SERPER_API_KEY is not set")
    try:
        response = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            json={"q": query, "num": num},
            timeout=timeout,
        )
        data = response.json()
        organic = [
            {key: row.get(key) for key in ("title", "link", "snippet", "date")}
            for row in data.get("organic", [])[:num]
            if isinstance(row, dict)
        ]
        return RetrievalResult(target, "ok" if response.ok else "error", "Serper", data={"organic": organic})
    except Exception as exc:
        return RetrievalResult(target, "error", "Serper", error=str(exc))


def _formula_to_rruff_ideal_formula(formula: str) -> str:
    compact = re.sub(r"[^A-Za-z0-9]", "", str(formula or ""))
    tokens = _FORMULA_TOKEN_RE.findall(compact)
    if not tokens or "".join(symbol + count for symbol, count in tokens) != compact:
        return ""
    pieces: list[str] = []
    for symbol, count in tokens:
        if symbol not in _ELEMENT_SYMBOLS:
            return ""
        pieces.append(symbol)
        if count:
            pieces.append(f"_{count}_")
    return "".join(pieces)


def _rruff_search_hash(field_id: str, value: str) -> str:
    payload = {
        "dt_id": _RRUFF_DATASET_ID,
        str(field_id): value,
        "sort_by": [{"sort_df_id": _RRUFF_ID_FIELD_ID, "sort_dir": "asc"}],
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _rruff_html_payload(response: requests.Response) -> str:
    response.raise_for_status()
    try:
        data = response.json()
    except Exception:
        return response.text
    if isinstance(data, dict):
        nested = data.get("d")
        if isinstance(nested, dict) and isinstance(nested.get("html"), str):
            return str(nested["html"])
        if isinstance(data.get("html"), str):
            return str(data["html"])
    return response.text


def _rruff_display_html_for_search(field_id: str, value: str, *, timeout: float) -> str:
    query_hash = _rruff_search_hash(field_id, value)
    url = f"{_RRUFF_BASE_URL}/odr/search/display/0/{query_hash}"
    response = requests.get(url, headers=_RRUFF_HEADERS, timeout=timeout)
    return _rruff_html_payload(response)


def _rruff_record_ids_from_html(html_text: str, *, max_records: int = 5) -> list[str]:
    patterns = (
        r"id=[\"']ShortResults_(\d+)[\"']",
        r"/odr/view/(\d+)\b",
        r"\bShortResults_(\d+)\b",
    )
    record_ids: list[str] = []
    seen: set[str] = set()
    for pattern in patterns:
        for match in re.finditer(pattern, html_text or ""):
            record_id = match.group(1)
            if int(record_id) < 10000:
                continue
            if record_id in seen:
                continue
            record_ids.append(record_id)
            seen.add(record_id)
            if len(record_ids) >= max_records:
                return record_ids
    return record_ids


def _rruff_full_record_html(record_id: str, *, timeout: float) -> str:
    url = f"{_RRUFF_BASE_URL}/odr/view/{quote(str(record_id))}"
    response = requests.get(url, headers=_RRUFF_HEADERS, timeout=timeout)
    return _rruff_html_payload(response)


def _rruff_raman_file_entries(html_text: str, *, max_files: int = 12) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    seen_file_ids: set[str] = set()
    pattern = re.compile(
        r"(?:file_data\[(?P<dr_id>\d+)\]|\[['\"]file_data['\"]\]\[(?P<quoted_dr_id>\d+)\])\s*=\s*\{(?P<body>.*?)\};",
        re.DOTALL,
    )
    for match in pattern.finditer(html_text or ""):
        body = html.unescape(match.group("body"))
        file_id_match = re.search(r'"file_id"\s*:\s*(\d+)', body) or re.search(r"file_url\s*\+\s*(\d+)", body)
        if not file_id_match:
            continue
        file_id = file_id_match.group(1)
        if file_id in seen_file_ids:
            continue
        legend_match = re.search(r'"legend"\s*:\s*"([^"]*)"', body)
        entries.append(
            {
                "dr_id": match.group("dr_id") or match.group("quoted_dr_id") or "",
                "file_id": file_id,
                "legend": html.unescape(legend_match.group(1)) if legend_match else "",
            }
        )
        seen_file_ids.add(file_id)
        if len(entries) >= max_files:
            break
    return entries


def _looks_like_two_column_payload(text: str) -> bool:
    numeric_rows = 0
    for line in str(text or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = re.split(r"[\s,;]+", stripped)
        if len(parts) < 2:
            continue
        try:
            float(parts[0])
            float(parts[1])
        except ValueError:
            continue
        numeric_rows += 1
        if numeric_rows >= 3:
            return True
    return False


def _download_rruff_spectrum_text(file_id: str, *, timeout: float) -> tuple[str, str]:
    url = f"{_RRUFF_BASE_URL}/odr/view/downloadfile/{quote(str(file_id))}"
    response = requests.get(url, headers={"User-Agent": _RRUFF_HEADERS["User-Agent"]}, timeout=timeout)
    response.raise_for_status()
    text = response.text
    header = text[:3000].upper()
    if "RAMAN" not in header or not _looks_like_two_column_payload(text):
        raise ValueError("downloaded RRUFF file is not a Raman two-column spectrum")
    return url, text


def _rruff_search_values_for_target(target: RetrievalTarget) -> list[tuple[str, str, str]]:
    searches: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    query = str(target.query or "")
    for match in re.finditer(r"\bR\d{6}\b", query, flags=re.IGNORECASE):
        value = match.group(0).upper()
        key = (_RRUFF_ID_FIELD_ID, value)
        if key not in seen:
            searches.append((_RRUFF_ID_FIELD_ID, value, f"rruff_id:{value}"))
            seen.add(key)
    for match in _FORMULA_RE.finditer(query):
        if not _looks_like_material_formula(query, match):
            continue
        value = _formula_to_rruff_ideal_formula(match.group(0))
        if not value:
            continue
        key = (_RRUFF_FORMULA_FIELD_ID, value)
        if key not in seen:
            searches.append((_RRUFF_FORMULA_FIELD_ID, value, f"formula:{match.group(0)}"))
            seen.add(key)
    return searches


def _retrieve_rruff_spectrum(target: RetrievalTarget, *, timeout: float) -> RetrievalResult:
    searches = _rruff_search_values_for_target(target)
    if not searches:
        return RetrievalResult(asdict(target), "skipped", "RRUFF", error="No RRUFF id or material formula was found")

    errors: list[str] = []
    for field_id, value, label in searches:
        try:
            search_html = _rruff_display_html_for_search(field_id, value, timeout=timeout)
            record_ids = _rruff_record_ids_from_html(search_html)
            html_pages = [("search", search_html)]
            for record_id in record_ids:
                html_pages.append((record_id, _rruff_full_record_html(record_id, timeout=timeout)))

            for record_id, record_html in html_pages:
                for entry in _rruff_raman_file_entries(record_html):
                    try:
                        url, text = _download_rruff_spectrum_text(entry["file_id"], timeout=timeout)
                    except Exception as exc:
                        errors.append(f"{label}/{record_id}/{entry['file_id']}: {exc}")
                        continue
                    annotated_text = (
                        f"##RETRIEVAL_SOURCE=RRUFF_ODR\n"
                        f"##RRUFF_SEARCH={label}\n"
                        f"##RRUFF_RECORD_ID={record_id}\n"
                        f"##RRUFF_FILE_ID={entry['file_id']}\n"
                        f"##RRUFF_LEGEND={entry.get('legend', '')}\n"
                        f"{text}"
                    )
                    return RetrievalResult(
                        asdict(target),
                        "ok",
                        "rruff_spectrum_text",
                        url=url,
                        data=annotated_text,
                    )
            errors.append(f"{label}: no downloadable Raman file entries found")
        except Exception as exc:
            errors.append(f"{label}: {exc}")
    return RetrievalResult(asdict(target), "error", "RRUFF", error="; ".join(errors)[:1200])


def _retrieve_pubchem(target: RetrievalTarget, *, timeout: float) -> RetrievalResult:
    if target.target_type == "pubchem_cid":
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"
            f"{quote(target.query)}/property/CanonicalSMILES,IsomericSMILES,InChI,InChIKey,MolecularFormula/JSON"
        )
    elif target.target_type == "inchi":
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchi/property/"
            f"CanonicalSMILES,IsomericSMILES,InChI,InChIKey,MolecularFormula/JSON?inchi={quote(target.query)}"
        )
    else:
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            f"{quote(target.query)}/property/CanonicalSMILES,IsomericSMILES,InChI,InChIKey,MolecularFormula/JSON"
        )
    try:
        status, data = _http_get_json(url, timeout=timeout)
        return RetrievalResult(asdict(target), "ok" if status == 200 else "error", "PubChem", url=url, data=data)
    except Exception as exc:
        return RetrievalResult(asdict(target), "error", "PubChem", url=url, error=str(exc))


def _retrieve_uniprot(target: RetrievalTarget, *, timeout: float) -> RetrievalResult:
    url = f"https://rest.uniprot.org/uniprotkb/{quote(target.query)}.fasta"
    try:
        response = requests.get(url, timeout=timeout)
        data = response.text[:5000]
        return RetrievalResult(asdict(target), "ok" if response.ok and data.startswith(">") else "error", "UniProt", url=url, data=data)
    except Exception as exc:
        return RetrievalResult(asdict(target), "error", "UniProt", url=url, error=str(exc))


def _retrieve_contextual(target: RetrievalTarget, *, timeout: float) -> list[RetrievalResult]:
    query_by_type = {
        "icsd_number": f"ICSD {target.query} COD CIF Materials Project",
        "material_formula": f"{target.query} CIF COD Materials Project RRUFF",
        "rruff_raman_query": target.query,
        "chembl_id": target.query,
        "ncbi_accession": target.query,
        "geo_accession": target.query,
        "sdss_object": target.query,
        "gaia_source": f"Gaia source {target.query}",
        "general_web_search": target.query,
    }
    query = query_by_type.get(target.target_type, target.query)
    result = _serper_search(query, timeout=timeout)
    result_dict = asdict(result)
    result_dict["target"] = asdict(target)
    return [RetrievalResult(**result_dict)]


def retrieve_target(target: RetrievalTarget, *, timeout: float = 30.0) -> list[RetrievalResult]:
    if target.target_type in {"pubchem_cid", "inchi", "compound_name"}:
        return [_retrieve_pubchem(target, timeout=timeout)]
    if target.target_type == "uniprot_accession":
        return [_retrieve_uniprot(target, timeout=timeout)]
    if target.target_type == "rruff_raman_query":
        spectrum_result = _retrieve_rruff_spectrum(target, timeout=timeout)
        if spectrum_result.status == "ok":
            return [spectrum_result]
        return [spectrum_result, *_retrieve_contextual(target, timeout=timeout)]
    return _retrieve_contextual(target, timeout=timeout)


def build_retrieval_artifact(
    *,
    graph_path: Path,
    gate_report_path: Path | None = None,
    claim_ids: list[str] | None = None,
    accepted_only: bool = True,
    max_targets_per_claim: int = 12,
    timeout: float = 30.0,
    enable_web: bool = True,
) -> dict[str, Any]:
    doc = load_argument_graph(graph_path)
    requested_claim_ids = list(claim_ids or [])
    gate_report: dict[str, Any] = {}
    if gate_report_path is not None:
        gate_report = json.loads(gate_report_path.read_text(encoding="utf-8"))
        requested_claim_ids.extend(gate_report_claim_ids(gate_report, accepted_only=accepted_only))
    requested_claim_ids = list(dict.fromkeys(_clean_text(item) for item in requested_claim_ids if _clean_text(item)))
    candidates: list[dict[str, Any]] = []
    for claim_id in requested_claim_ids:
        text, refs = candidate_text_for_claim(doc, claim_id)
        targets = extract_retrieval_targets_from_text(
            text,
            discipline=str(doc.get("discipline") or ""),
            required_for=claim_id,
            max_targets=max_targets_per_claim,
        )
        results: list[dict[str, Any]] = []
        if enable_web:
            for target in targets:
                results.extend(asdict(item) for item in retrieve_target(target, timeout=timeout))
        candidates.append(
            {
                "claim_id": claim_id,
                "reference_count": len(refs),
                "target_count": len(targets),
                "targets": [asdict(target) for target in targets],
                "results": results,
            }
        )
    return {
        "artifact_type": "code_audit_retrieval_artifact",
        "source_graph": str(graph_path.resolve()),
        "gate_report": str(gate_report_path.resolve()) if gate_report_path else "",
        "accepted_only": accepted_only,
        "enable_web": enable_web,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "source_policy": {
            "retrieval_only": True,
            "not_an_oracle": True,
            "requires_frozen_review_before_qa": True,
        },
    }
