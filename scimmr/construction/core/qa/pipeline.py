"""QA orchestration: select subgraph, build gold derivation, optionally call LLM stages."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
import logging
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from scimmr.construction.core.qa.constants import (
    QUESTION_RUBRIC_CRITICAL_DIMENSIONS,
    QUESTION_RUBRIC_DIMENSION_WEIGHTS,
    QUESTION_RUBRIC_DIMENSIONS,
    QUESTION_RUBRIC_PASSING_SCORE,
)
from scimmr.construction.core.qa.generation import (
    evaluate_question_rubric_with_llm,
    generate_question_planner_with_llm,
    generate_question_with_llm,
    generate_standard_answer_with_llm,
    rewrite_question_with_llm,
)
from scimmr.construction.core.qa.hard_checks import evaluate_question_hard_checks
from scimmr.construction.core.qa.retrieval_adapter import (
    RetrievalTarget,
    extract_retrieval_targets_from_text,
    extract_science_tool_schema_cues_from_text,
    reference_source_text_for_nodes,
    science_tool_families_from_schema_cues,
)
from scimmr.construction.core.qa.science_execution_agent import run_science_execution_agent
from scimmr.construction.core.qa.science_tool_adapter import run_science_tools_on_retrieval_artifact
from scimmr.construction.core.qa.subgraph import (
    backward_witness_for_claim,
    best_focal_claim_and_witness,
    compute_proven_conjunction,
    enumerate_claim_witness_candidates,
    load_argument_graph,
    select_diverse_claim_witness_candidates,
    subgraph_from_node_set,
    subgraph_from_proven,
)
from scimmr.construction.core.qa.trajectory import build_gold_derivation
from scimmr.construction.prompts.registry import resolve_discipline, resolve_prompt_profile
from scimmr.construction.shared.config import TEXT_MODEL
from scimmr.construction.shared.json_parse import extract_json_object
from scimmr.construction.shared.llm import (
    build_llm,
    collect_llm_token_usage,
    invoke_llm,
    invoke_structured_llm,
    message_text,
    summarize_llm_token_usage,
)
logger = logging.getLogger(__name__)

_MAX_QUESTION_REWRITE_ATTEMPTS = 6
_MAX_QA_CANDIDATES = 4
_DEFAULT_CODE_AUDIT_LLM_GATE_MAX_CANDIDATES = _MAX_QA_CANDIDATES
_DEFAULT_SCIENCE_TOOL_GATE_MAX_CANDIDATES = _MAX_QA_CANDIDATES
_LEGACY_REF_ID_RE = re.compile(r"\bref_\d+\b")
_QA_MODE_DEFAULT = "default"
_QA_MODE_CODE_AUDIT = "code_audit"
_QA_MODE_MIXED_CODE_AUDIT = "mixed_code_audit"
_SUPPORTED_QA_MODES = {_QA_MODE_DEFAULT, _QA_MODE_CODE_AUDIT, _QA_MODE_MIXED_CODE_AUDIT}
_SCIENCE_TOOL_STEM_FORBIDDEN_NAMES: tuple[str, ...] = (
    "pandas",
    "numpy",
    "scipy",
    "RDKit",
    "Biopython",
    "astropy",
    "pymatgen",
    "PubChem",
    "ChEMBL",
    "UniProt",
    "NCBI",
    "GEO",
    "RRUFF",
    "SDSS",
    "Gaia",
    "Serper",
)
_CODE_AUDIT_METRIC_KEYWORDS: tuple[str, ...] = (
    "accuracy",
    "auc",
    "precision",
    "recall",
    "f1",
    "rmse",
    "mae",
    "r2",
    "score",
    "metric",
    "performance",
    "prediction",
    "predictive",
    "classification",
    "sensitivity",
    "specificity",
    "ic10",
    "activity",
    "yield",
    "titer",
    "concentration",
    "fold",
    "%",
    "±",
)
_CODE_AUDIT_DATA_KEYWORDS: tuple[str, ...] = (
    "table",
    "matrix",
    "heatmap",
    "curve",
    "scatter",
    "histogram",
    "distribution",
    "trajectory",
    "time series",
    "dataset",
    "benchmark",
    "row",
    "column",
    "category",
    "class",
    "cluster",
    "network",
    "graph",
    "sequence",
    "alignment",
    "coordinate",
    "pixel",
    "mask",
    "segmentation",
)
_CODE_AUDIT_COMPARISON_KEYWORDS: tuple[str, ...] = (
    "outperform",
    "better",
    "best",
    "highest",
    "lower",
    "higher",
    "improve",
    "baseline",
    "versus",
    "relative to",
    "compared",
    "comparison",
    "rank",
    "ranking",
    "stable",
    "robust",
    "generaliz",
    "validation",
    "external",
    "competitive",
    "superior",
    "stronger",
    "weaker",
    "reduced",
    "similar",
    "comparable",
)
_CODE_AUDIT_METHOD_KEYWORDS: tuple[str, ...] = (
    "error",
    "uncertainty",
    "standard error",
    "stderr",
    "variability",
    "misclassification",
    "false positive",
    "false negative",
    "significant",
    "p =",
    "p-value",
    "confidence",
    "interval",
    "regression",
    "linear",
    "slope",
    "intercept",
    "fit",
    "fitting",
    "qsar",
    "cross-validation",
    "external validation",
    "test set",
    "hold-out",
    "held-out",
    "model",
    "baseline",
    "variant",
)
_CODE_AUDIT_OPERATION_KEYWORDS: tuple[str, ...] = (
    "extract",
    "transcribe",
    "digitize",
    "parse",
    "compute",
    "calculate",
    "recompute",
    "count",
    "sort",
    "filter",
    "group",
    "aggregate",
    "rank",
    "compare",
    "plot",
    "fit",
    "simulate",
    "resample",
    "bootstrap",
    "classify",
    "cluster",
)
_CODE_AUDIT_DOMAIN_KEYWORDS: tuple[str, ...] = (
    "arrhenius",
    "ln(k)",
    "ln k",
    "1/t",
    "activation energy",
    "活化能",
    "ea",
    "prefactor",
    "pre-exponential",
    "ln(a)",
    "ln a",
    "前因子",
    "截距",
    "temperature window",
    "温度窗口",
    "rate constant",
    "速率常数",
)
_CODE_AUDIT_SCIENCE_KEYWORDS: tuple[str, ...] = (
    "smiles",
    "inchi",
    "fingerprint",
    "tanimoto",
    "scaffold",
    "rdkit",
    "protein",
    "gene",
    "motif",
    "fasta",
    "uniprot",
    "sequence",
    "redshift",
    "bao",
    "cosmology",
    "parallax",
    "spectrum",
    "spectra",
    "raman",
    "wavenumber",
    "peak",
    "icsd",
    "cod",
    "rruff",
    "pymatgen",
    "materials project",
    "gaia",
    "sdss",
)
_CODE_AUDIT_RETRIEVAL_KEYWORDS: tuple[str, ...] = (
    "pubchem",
    "chembl",
    "uniprot",
    "ncbi",
    "genbank",
    "ensembl",
    "icsd",
    "cod",
    "rruff",
    "materials project",
    "simbad",
    "gaia",
    "sdss",
)
_EXPLICIT_RETRIEVAL_PATTERNS: tuple[str, ...] = (
    r"\bCHEMBL\d+\b",
    r"\b(?:PubChem\s*)?CID[:\s#-]*\d{2,}\b",
    r"\bInChI=[A-Za-z0-9+./;(),=\\-]+",
    r"\b(?:NP|XP|YP|NM|XM|NC|NZ|CP|GCF|GCA)_[0-9]+(?:\.[0-9]+)?\b",
    r"\bGSE[0-9]{3,}\b",
    r"\bICSD\s*(?:No\.?|#)?\s*[:#]?\s*\d{3,}\b",
    r"\bSDSS\s+J[0-9]{4,}[+-][0-9]{4,}\b",
    r"\bGaia\s+(?:DR\d+\s+)?[Ss]ource\s*[:#]?\s*\d{8,}\b",
)
_CODE_AUDIT_WIDE_SCIENCE_KEYWORDS: tuple[str, ...] = (
    *_CODE_AUDIT_SCIENCE_KEYWORDS,
    "compound",
    "ligand",
    "molecule",
    "molecular",
    "descriptor",
    "substrate",
    "inhibitor",
    "enzyme",
    "protein",
    "peptide",
    "residue",
    "mutation",
    "variant",
    "gene expression",
    "transcriptomic",
    "pathway",
    "phase",
    "crystal",
    "crystalline",
    "structure",
    "cif",
    "xrd",
    "x-ray diffraction",
    "rietveld",
    "diffraction",
    "lattice",
    "space group",
    "band gap",
    "adsorption",
    "catalyst",
    "zeolite",
    "mof",
    "dft",
    "phonon",
    "luminosity",
    "distance modulus",
    "catalog",
)
_CODE_AUDIT_WIDE_CONTEXT_KEYWORDS: tuple[str, ...] = (
    "identifier",
    "accession",
    "database",
    "standard",
    "reference spectrum",
    "experimental spectrum",
    "computed spectrum",
    "phase context",
    "identity",
    "annotation",
    "catalog",
    "metadata",
)
_PAPER_LOCAL_BENCHMARK_TERMS: tuple[str, ...] = (
    "benchmark",
    "baseline",
    "leaderboard",
    "dataset",
    "split",
    "fold",
    "class",
    "subset",
    "ablation",
    "generalization",
    "held-out",
    "hold-out",
    "external validation",
)
_PAPER_LOCAL_UNCERTAINTY_TERMS: tuple[str, ...] = (
    "uncertainty",
    "standard error",
    "stderr",
    "standard deviation",
    "variance",
    "confidence",
    "confidence interval",
    "significant",
    "p-value",
    "p =",
    "p <",
    "error bar",
)
_PAPER_LOCAL_RANKING_TERMS: tuple[str, ...] = (
    "rank",
    "ranking",
    "margin",
    "gap",
    "difference",
    "improve",
    "outperform",
    "better",
    "best",
    "average",
    "avg",
)
_PAPER_LOCAL_COUNT_TERMS: tuple[str, ...] = (
    "count",
    "counts",
    "number",
    "ratio",
    "percentage",
    "fraction",
    "distribution",
    "frequency",
)
_CODE_AUDIT_LLM_GATE_SCHEMA: dict[str, Any] = {
    "title": "CodeAuditGateReview",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "keep_for_code_qa": {"type": "boolean"},
        "code_necessity": {"type": "string", "enum": ["essential", "useful", "incidental"]},
        "claim_relevance": {"type": "string", "enum": ["direct", "partial", "weak"]},
        "visible_only_sufficiency": {
            "type": "string",
            "enum": ["sufficient", "needs_computation", "needs_external_context", "insufficient"],
        },
        "leakage_risk": {"type": "string", "enum": ["low", "medium", "high"]},
        "suggested_tool_families": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "required_inputs": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "expected_operations": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "why_not_visible_only": {"type": "string"},
        "risk_flags": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "reason": {"type": "string"},
    },
    "required": [
        "keep_for_code_qa",
        "code_necessity",
        "claim_relevance",
        "visible_only_sufficiency",
        "leakage_risk",
        "suggested_tool_families",
        "required_inputs",
        "expected_operations",
        "why_not_visible_only",
        "risk_flags",
        "reason",
    ],
}
_SCIENCE_TOOL_TARGET_TYPES: frozenset[str] = frozenset(
    {
        "pubchem_cid",
        "inchi",
        "chembl_id",
        "uniprot_accession",
        "ncbi_accession",
        "geo_accession",
        "sdss_object",
        "gaia_source",
        "icsd_number",
        "material_formula",
        "rruff_raman_query",
        "spectrum_text",
    }
)
_SCIENCE_TOOL_LOCAL_TARGET_TYPES: frozenset[str] = frozenset(
    {
        "material_formula",
        "sdss_object",
        "gaia_source",
        "spectrum_text",
    }
)
_SCIENCE_TOOL_STRONG_TARGET_TYPES: frozenset[str] = frozenset(
    {
        "pubchem_cid",
        "inchi",
        "chembl_id",
        "uniprot_accession",
        "ncbi_accession",
        "geo_accession",
        "sdss_object",
        "gaia_source",
        "icsd_number",
        "material_formula",
        "rruff_raman_query",
        "spectrum_text",
    }
)
_SCIENCE_TOOL_GATE_ONLY_TARGET_TYPES: frozenset[str] = frozenset(_SCIENCE_TOOL_STRONG_TARGET_TYPES)
_SCIENCE_TOOL_FAMILY_FOCUS_TERMS: dict[str, tuple[str, ...]] = {
    "molecular_chemistry": ("chembl", "compound", "molecule", "structure", "inhibitor", "activity"),
    "sequence_biology": ("sequence", "protein", "gene", "accession", "motif", "alignment"),
    "materials_chemistry": ("formula", "material", "perovskite", "oxide", "structure", "icsd"),
    "spectroscopy": ("raman", "spectrum", "spectra", "peak", "wavenumber", "rruff"),
    "astronomy": ("sdss", "gaia", "coordinate", "redshift", "parallax", "spectrum"),
    "mixed_science": ("spectrum", "structure", "sequence", "identifier"),
}
_SCIENCE_TOOL_GATE_SCHEMA: dict[str, Any] = {
    "title": "ScienceToolGateReview",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "keep_for_science_tool_qa": {"type": "boolean"},
        "science_tool_necessity": {"type": "string", "enum": ["essential", "useful", "incidental"]},
        "claim_relevance": {"type": "string", "enum": ["direct", "partial", "weak"]},
        "tool_reasoning_role": {
            "type": "string",
            "enum": [
                "essential_intermediate",
                "execution_enabling_retrieval",
                "supporting_intermediate",
                "optional_metadata",
                "detached",
            ],
        },
        "subgraph_integration": {"type": "string", "enum": ["central", "connected", "weak", "local_tool_only"]},
        "tool_input_status": {"type": "string", "enum": ["paper_local", "retrieval_needed", "missing"]},
        "expected_artifact_strength": {"type": "string", "enum": ["strong", "medium", "weak"]},
        "leakage_risk": {"type": "string", "enum": ["low", "medium", "high"]},
        "tool_family": {
            "type": "string",
            "enum": [
                "molecular_chemistry",
                "sequence_biology",
                "materials_chemistry",
                "spectroscopy",
                "astronomy",
                "mixed_science",
            ],
        },
        "required_inputs": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "expected_operations": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "expected_tool_outputs": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "tool_dependent_intermediate_conclusion": {"type": "string"},
        "bridge_to_claim": {"type": "string"},
        "why_science_tool_needed": {"type": "string"},
        "risk_flags": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "reason": {"type": "string"},
    },
    "required": [
        "keep_for_science_tool_qa",
        "science_tool_necessity",
        "claim_relevance",
        "tool_reasoning_role",
        "subgraph_integration",
        "tool_input_status",
        "expected_artifact_strength",
        "leakage_risk",
        "tool_family",
        "required_inputs",
        "expected_operations",
        "expected_tool_outputs",
        "tool_dependent_intermediate_conclusion",
        "bridge_to_claim",
        "why_science_tool_needed",
        "risk_flags",
        "reason",
    ],
}


def _question_text(payload: dict[str, Any]) -> str:
    return str(payload.get("question") or "").strip()


def _normalize_qa_mode(qa_mode: str | None) -> str:
    normalized = str(qa_mode or _QA_MODE_DEFAULT).strip().lower()
    if normalized not in _SUPPORTED_QA_MODES:
        raise ValueError(
            f"unsupported qa_mode {qa_mode!r}; expected one of {sorted(_SUPPORTED_QA_MODES)}"
        )
    return normalized


def _node_text_for_mode(node: dict[str, Any]) -> str:
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    parts = [
        node.get("id"),
        node.get("type"),
        node.get("label"),
        node.get("visual_evidence_text"),
        node.get("caption_text"),
        node.get("introduction"),
    ]
    if isinstance(attrs, dict):
        parts.extend(attrs.values())
    return " ".join(str(part or "") for part in parts).lower()


def _keyword_hits(text: str, keywords: tuple[str, ...]) -> list[str]:
    lowered = str(text or "").lower()
    hits: list[str] = []
    for keyword in keywords:
        if keyword == "ea":
            if re.search(r"(?<![a-z0-9])ea(?![a-z0-9])", lowered):
                hits.append(keyword)
            continue
        if keyword in lowered:
            hits.append(keyword)
    return hits


def _explicit_retrieval_hits(text: str) -> list[str]:
    lowered = str(text or "").lower()
    hits: list[str] = []
    for pattern in _EXPLICIT_RETRIEVAL_PATTERNS:
        if re.search(pattern, lowered, flags=re.IGNORECASE):
            hits.append(pattern)
    return hits


def _dedupe_strings(items: list[str] | tuple[str, ...], *, max_items: int | None = None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        value = re.sub(r"\s+", " ", str(item or "").strip())
        if not value:
            continue
        key = value.lower()
        if key in seen:
            continue
        out.append(value)
        seen.add(key)
        if max_items is not None and len(out) >= max_items:
            break
    return out


def _audit_profile_from_hits(
    domain_hits: list[str],
    metric_hits: list[str],
    method_hits: list[str],
    science_hits: list[str] | None = None,
    retrieval_hits: list[str] | None = None,
) -> str:
    science_hit_set = set(science_hits or [])
    retrieval_hit_set = set(retrieval_hits or [])
    if retrieval_hit_set:
        if science_hit_set & {"smiles", "inchi", "fingerprint", "tanimoto", "scaffold", "rdkit"}:
            return "molecular_identifier_audit"
        if science_hit_set & {"protein", "gene", "motif", "fasta", "uniprot", "sequence"}:
            return "sequence_identifier_audit"
        if science_hit_set & {
            "spectrum",
            "spectra",
            "raman",
            "wavenumber",
            "peak",
            "icsd",
            "cod",
            "rruff",
            "pymatgen",
            "materials project",
        }:
            return "material_spectrum_retrieval_audit"
        return "external_retrieval_audit"
    if science_hit_set & {"redshift", "bao", "cosmology", "parallax"}:
        return "physics_parameter_audit"
    if science_hit_set & {"spectrum", "spectra", "raman", "wavenumber", "peak"}:
        return "spectrum_or_peak_audit"
    if any(hit in {"arrhenius", "ln(k)", "ln k", "1/t", "activation energy", "活化能", "ea"} for hit in domain_hits):
        return "arrhenius_fit_audit"
    if any(hit in {"regression", "linear", "slope", "intercept", "fit", "fitting", "qsar"} for hit in method_hits):
        return "regression_or_qsar_audit"
    if any(hit in {"accuracy", "auc", "precision", "recall", "f1", "performance", "prediction", "classification"} for hit in metric_hits):
        return "predictive_performance_audit"
    return "code_operation_audit"


def _code_audit_candidate_signal(doc: dict[str, Any], node_ids: set[str]) -> dict[str, Any]:
    nb = {
        str(node.get("id") or ""): node
        for node in doc.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "")
    }
    scoped_texts = [
        _node_text_for_mode(node)
        for node_id, node in nb.items()
        if node_id in node_ids
    ]
    text = "\n".join(scoped_texts)
    domain_hits = _keyword_hits(text, _CODE_AUDIT_DOMAIN_KEYWORDS)
    metric_hits = _keyword_hits(text, _CODE_AUDIT_METRIC_KEYWORDS)
    data_hits = _keyword_hits(text, _CODE_AUDIT_DATA_KEYWORDS)
    comparison_hits = _keyword_hits(text, _CODE_AUDIT_COMPARISON_KEYWORDS)
    method_hits = _keyword_hits(text, _CODE_AUDIT_METHOD_KEYWORDS)
    operation_hits = _keyword_hits(text, _CODE_AUDIT_OPERATION_KEYWORDS)
    science_hits = _keyword_hits(text, _CODE_AUDIT_SCIENCE_KEYWORDS)
    retrieval_keyword_hits = _keyword_hits(text, _CODE_AUDIT_RETRIEVAL_KEYWORDS)
    explicit_retrieval_hits = _explicit_retrieval_hits(text)
    retrieval_hits = retrieval_keyword_hits + explicit_retrieval_hits
    data_or_metric_hits = metric_hits + data_hits + science_hits
    method_or_operation_hits = method_hits + operation_hits
    required_hits = [data_or_metric_hits, method_or_operation_hits]
    local_code_candidate = bool(
        data_or_metric_hits
        and method_or_operation_hits
        and (comparison_hits or len(data_or_metric_hits) + len(method_or_operation_hits) >= 3)
    )
    retrieval_code_candidate = bool(explicit_retrieval_hits and (science_hits or comparison_hits))
    is_candidate = local_code_candidate or retrieval_code_candidate
    return {
        "required_keyword_hits": required_hits,
        "optional_keyword_hits": domain_hits + comparison_hits + retrieval_hits,
        "required_group_count": sum(1 for hits in required_hits if hits),
        "optional_keyword_count": len(domain_hits) + len(comparison_hits) + len(retrieval_hits),
        "science_keyword_hits": science_hits,
        "retrieval_keyword_hits": retrieval_keyword_hits,
        "explicit_retrieval_hits": explicit_retrieval_hits,
        "audit_profile": _audit_profile_from_hits(
            domain_hits,
            metric_hits,
            method_hits,
            science_hits=science_hits,
            retrieval_hits=retrieval_hits,
        ),
        "is_code_audit_candidate": is_candidate,
    }


def _code_audit_broad_candidate_signal(
    doc: dict[str, Any],
    node_ids: set[str],
    *,
    strict_signal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    nb = {
        str(node.get("id") or ""): node
        for node in doc.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "")
    }
    text = "\n".join(
        _node_text_for_mode(node)
        for node_id, node in nb.items()
        if node_id in node_ids
    )
    strict = strict_signal if isinstance(strict_signal, dict) else _code_audit_candidate_signal(doc, node_ids)
    domain_hits = _keyword_hits(text, _CODE_AUDIT_DOMAIN_KEYWORDS)
    metric_hits = _keyword_hits(text, _CODE_AUDIT_METRIC_KEYWORDS)
    data_hits = _keyword_hits(text, _CODE_AUDIT_DATA_KEYWORDS)
    comparison_hits = _keyword_hits(text, _CODE_AUDIT_COMPARISON_KEYWORDS)
    method_hits = _keyword_hits(text, _CODE_AUDIT_METHOD_KEYWORDS)
    operation_hits = _keyword_hits(text, _CODE_AUDIT_OPERATION_KEYWORDS)
    science_hits = _keyword_hits(text, _CODE_AUDIT_WIDE_SCIENCE_KEYWORDS)
    retrieval_keyword_hits = _keyword_hits(text, _CODE_AUDIT_RETRIEVAL_KEYWORDS)
    context_hits = _keyword_hits(text, _CODE_AUDIT_WIDE_CONTEXT_KEYWORDS)
    explicit_retrieval_hits = _explicit_retrieval_hits(text)
    scientific_context_hits = science_hits + retrieval_keyword_hits + context_hits + explicit_retrieval_hits
    quantitative_context_hits = metric_hits + data_hits + method_hits + operation_hits
    is_strict = bool(strict.get("is_code_audit_candidate"))
    is_broad = bool(
        is_strict
        or scientific_context_hits
        or domain_hits
        or (
            (metric_hits or data_hits)
            and (method_hits or operation_hits or comparison_hits)
        )
    )
    signal_score = (
        (6 if is_strict else 0)
        + min(len(scientific_context_hits), 6)
        + min(len(domain_hits), 3)
        + min(len(quantitative_context_hits), 5)
        + min(len(comparison_hits), 3)
    )
    return {
        "is_broad_code_audit_candidate": is_broad,
        "signal_score": signal_score,
        "strict_code_audit_candidate": is_strict,
        "domain_keyword_hits": _dedupe_strings(domain_hits),
        "metric_keyword_hits": _dedupe_strings(metric_hits),
        "data_keyword_hits": _dedupe_strings(data_hits),
        "comparison_keyword_hits": _dedupe_strings(comparison_hits),
        "method_keyword_hits": _dedupe_strings(method_hits),
        "operation_keyword_hits": _dedupe_strings(operation_hits),
        "science_keyword_hits": _dedupe_strings(science_hits),
        "retrieval_keyword_hits": _dedupe_strings(retrieval_keyword_hits),
        "context_keyword_hits": _dedupe_strings(context_hits),
        "explicit_retrieval_hits": explicit_retrieval_hits,
    }


def _node_text_for_science_tool(node: dict[str, Any]) -> str:
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    parts = [
        node.get("id"),
        node.get("type"),
        node.get("label"),
        node.get("derived_statement"),
        node.get("visual_evidence_text"),
        node.get("caption_text"),
        node.get("introduction"),
    ]
    if isinstance(attrs, dict):
        parts.extend(attrs.values())
    return re.sub(r"\s+", " ", " ".join(str(part or "") for part in parts)).strip()


def _science_tool_scoped_text(doc: dict[str, Any], node_ids: set[str]) -> str:
    nodes = {
        str(node.get("id") or ""): node
        for node in doc.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "")
    }
    return "\n".join(
        _node_text_for_science_tool(node)
        for node_id, node in nodes.items()
        if node_id in node_ids
    )


def _reference_nodes_by_id(doc: dict[str, Any], reference_ids: list[str] | tuple[str, ...] | set[str]) -> list[dict[str, Any]]:
    nodes = {
        str(node.get("id") or ""): node
        for node in doc.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "")
    }
    out: list[dict[str, Any]] = []
    for ref_id in reference_ids:
        node = nodes.get(str(ref_id) or "")
        if isinstance(node, dict):
            out.append(node)
    return out


def _science_tool_candidate_text(
    doc: dict[str, Any],
    node_ids: set[str],
    *,
    reference_ids: list[str] | tuple[str, ...] | set[str] | None = None,
) -> tuple[str, str]:
    scoped_text = _science_tool_scoped_text(doc, node_ids)
    raw_reference_text = ""
    if reference_ids:
        raw_reference_text = reference_source_text_for_nodes(_reference_nodes_by_id(doc, reference_ids))
    pieces = [piece for piece in (scoped_text, raw_reference_text) if piece]
    return "\n".join(pieces), raw_reference_text


def _science_tool_focus_terms(science_signal: dict[str, Any]) -> list[str]:
    terms: list[str] = []
    for target in science_signal.get("targets") or []:
        if not isinstance(target, dict):
            continue
        query = str(target.get("query") or "").strip()
        if query:
            terms.append(query)
        label = str(target.get("label") or "").strip()
        if label:
            terms.append(label)
    terms.extend(_SCIENCE_TOOL_FAMILY_FOCUS_TERMS.get(str(science_signal.get("tool_family") or ""), ()))
    return _dedupe_strings([term for term in terms if len(term.strip()) >= 3], max_items=16)


def _science_tool_focus_snippets(text: str, focus_terms: list[str], *, max_items: int = 4) -> list[str]:
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized:
        return []
    snippets: list[str] = []
    seen: set[str] = set()
    window = 220
    for term in sorted((item for item in focus_terms if item), key=len, reverse=True):
        pattern = re.escape(term)
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if not match:
            continue
        start = max(0, match.start() - window // 2)
        end = min(len(normalized), match.end() + window // 2)
        snippet = normalized[start:end].strip()
        if start > 0:
            snippet = "..." + snippet
        if end < len(normalized):
            snippet = snippet + "..."
        key = snippet.lower()
        if key in seen:
            continue
        seen.add(key)
        snippets.append(snippet)
        if len(snippets) >= max_items:
            break
    if not snippets:
        fallback = normalized[: window + 40]
        if len(normalized) > len(fallback):
            fallback = fallback.rstrip() + "..."
        snippets.append(fallback)
    return snippets


def _science_tool_focus_payload(
    doc: dict[str, Any],
    candidate: Any,
    science_signal: dict[str, Any],
) -> dict[str, Any]:
    nodes = {
        str(node.get("id") or ""): node
        for node in doc.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "")
    }
    focus_terms = _science_tool_focus_terms(science_signal)
    witness_node_ids = tuple(sorted(str(item) for item in getattr(candidate, "witness_node_ids", ()) or ()))
    linked_witness_nodes: list[dict[str, str]] = []
    claim_chain_nodes: list[dict[str, str]] = []
    for node_id in witness_node_ids:
        node = nodes.get(node_id)
        if not isinstance(node, dict):
            continue
        node_type = str(node.get("type") or "").lower()
        if node_type in {"claim", "evidence"}:
            claim_chain_nodes.append(_node_gate_summary(node, max_chars=480))
        if node_type in {"figure_ref", "table_ref"}:
            continue
        text = _node_text_for_science_tool(node)
        if any(term.lower() in text.lower() for term in focus_terms):
            linked_witness_nodes.append(_node_gate_summary(node, max_chars=480))
        if len(linked_witness_nodes) >= 6:
            break
    reference_ids = tuple(str(item) for item in getattr(candidate, "reference_ids", ()) or ())
    raw_reference_text = reference_source_text_for_nodes(_reference_nodes_by_id(doc, reference_ids))
    executable_targets = [
        {
            "target_type": str(target.get("target_type") or ""),
            "query": str(target.get("query") or ""),
            "required_for": str(target.get("required_for") or ""),
        }
        for target in science_signal.get("targets") or []
        if isinstance(target, dict)
    ][:8]
    reference_snippets = _science_tool_focus_snippets(raw_reference_text, focus_terms, max_items=4)
    if not reference_snippets:
        reference_snippets = _science_tool_focus_snippets(
            str(science_signal.get("target_supporting_excerpt") or ""),
            focus_terms,
            max_items=3,
        )
    return {
        "focus_terms": focus_terms,
        "executable_targets": executable_targets,
        "tool_linked_witness_nodes": linked_witness_nodes,
        "claim_chain_nodes": claim_chain_nodes[:8],
        "tool_linked_reference_snippets": reference_snippets,
        "candidate_supporting_snippets": _science_tool_focus_snippets(
            str(science_signal.get("target_supporting_excerpt") or ""),
            focus_terms,
            max_items=3,
        ),
    }


def _science_tool_family_for_target(target_type: str) -> str:
    if target_type in {"pubchem_cid", "inchi", "chembl_id"}:
        return "molecular_chemistry"
    if target_type in {"uniprot_accession", "ncbi_accession", "geo_accession"}:
        return "sequence_biology"
    if target_type in {"material_formula", "icsd_number"}:
        return "materials_chemistry"
    if target_type in {"rruff_raman_query", "spectrum_text"}:
        return "spectroscopy"
    if target_type in {"sdss_object", "gaia_source"}:
        return "astronomy"
    return "mixed_science"


def _science_tool_family_from_targets(targets: list[RetrievalTarget]) -> str:
    families = {
        _science_tool_family_for_target(str(target.target_type or ""))
        for target in targets
        if str(target.target_type or "") in _SCIENCE_TOOL_TARGET_TYPES
    }
    families.discard("mixed_science")
    if len(families) == 1:
        return next(iter(families))
    if len(families) > 1:
        return "mixed_science"
    return "mixed_science"


def _science_tool_candidate_signal(
    doc: dict[str, Any],
    node_ids: set[str],
    *,
    claim_id: str = "",
    max_targets: int = 12,
    reference_ids: list[str] | tuple[str, ...] | set[str] | None = None,
) -> dict[str, Any]:
    text, raw_reference_text = _science_tool_candidate_text(doc, node_ids, reference_ids=reference_ids)
    all_targets = [
        target
        for target in extract_retrieval_targets_from_text(
            text,
            discipline=str(doc.get("discipline") or ""),
            required_for=claim_id,
            max_targets=max_targets,
        )
        if str(target.target_type or "") in _SCIENCE_TOOL_TARGET_TYPES
    ]
    schema_cue_hits = extract_science_tool_schema_cues_from_text(text)
    strong_targets = [
        target for target in all_targets if str(target.target_type or "") in _SCIENCE_TOOL_STRONG_TARGET_TYPES
    ]
    weak_targets = [
        target for target in all_targets if str(target.target_type or "") not in _SCIENCE_TOOL_STRONG_TARGET_TYPES
    ]
    strong_target_types = _dedupe_strings([str(target.target_type or "") for target in strong_targets], max_items=12)
    weak_target_types = _dedupe_strings([str(target.target_type or "") for target in weak_targets], max_items=12)
    tool_family = _science_tool_family_from_targets(strong_targets)
    if tool_family == "mixed_science" and not strong_targets:
        cue_families = science_tool_families_from_schema_cues(schema_cue_hits)
        if len(cue_families) == 1:
            tool_family = cue_families[0]
    local_target_count = sum(
        1 for target in strong_targets if str(target.target_type or "") in _SCIENCE_TOOL_LOCAL_TARGET_TYPES
    )
    schema_only = bool(schema_cue_hits) and not strong_targets
    target_provenance: list[str] = ["witness_text"]
    if raw_reference_text:
        target_provenance.append("paper_local_source_snippet")
    signal_tier = "schema_only"
    if strong_targets:
        signal_tier = "executable_strong"
    elif weak_targets:
        signal_tier = "executable_weak"
    return {
        "is_science_tool_candidate": bool(strong_targets),
        "signal_tier": signal_tier,
        "target_count": len(strong_targets),
        "local_target_count": local_target_count,
        "retrieval_needed": bool(strong_targets and local_target_count < len(strong_targets)),
        "target_types": strong_target_types,
        "executable_strong_count": len(strong_targets),
        "executable_weak_count": len(weak_targets),
        "schema_only_count": len(schema_cue_hits) if schema_only else 0,
        "executable_strong_target_types": strong_target_types,
        "executable_weak_target_types": weak_target_types,
        "schema_cue_hits": _dedupe_strings(schema_cue_hits, max_items=12),
        "targets": [asdict(target) for target in strong_targets],
        "weak_targets": [asdict(target) for target in weak_targets],
        "tool_family": tool_family,
        "paper_local_source_text_used": bool(raw_reference_text),
        "target_provenance": target_provenance,
        "target_supporting_excerpt": re.sub(r"\s+", " ", text).strip()[:320],
        "signal_score": len(strong_targets) * 6 + local_target_count * 2 + len(strong_target_types),
    }


def _science_tool_candidate_sort_key(item: tuple[Any, dict[str, Any]]) -> tuple[int, int, int, int, int, str]:
    candidate, signal = item
    provenance_rank = 1 if bool(signal.get("paper_local_source_text_used")) else 0
    return (
        int(signal.get("executable_strong_count") or 0),
        provenance_rank,
        int(getattr(candidate, "reference_count", 0)),
        int(getattr(candidate, "dependency_depth", 0)),
        int(signal.get("signal_score") or 0),
        str(getattr(candidate, "claim_id", "")),
    )


def _code_audit_sort_key(item: tuple[Any, dict[str, Any]]) -> tuple[int, int, int, int, int, str]:
    candidate, signal = item
    profile_rank = {
        "arrhenius_fit_audit": 4,
        "regression_or_qsar_audit": 3,
        "predictive_performance_audit": 2,
        "code_operation_audit": 1,
    }
    return (
        profile_rank.get(str(signal.get("audit_profile") or ""), 0),
        int(signal.get("required_group_count") or 0),
        int(signal.get("optional_keyword_count") or 0),
        int(getattr(candidate, "reference_count", 0)),
        int(getattr(candidate, "node_count", 0)),
        str(getattr(candidate, "claim_id", "")),
    )


def _best_code_audit_focal_claim_and_witness(
    doc: dict[str, Any],
    proven: set[str],
) -> tuple[str | None, set[str], dict[str, Any]]:
    nodes = doc.get("nodes") or []
    candidates: list[tuple[int, int, int, str, set[str], dict[str, Any]]] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        claim_id = str(node.get("id") or "").strip()
        if not claim_id or claim_id not in proven:
            continue
        if str(node.get("type", "") or "").lower() != "claim":
            continue
        witness = backward_witness_for_claim(claim_id, proven, doc)
        if not witness:
            continue
        signal = _code_audit_candidate_signal(doc, witness)
        if not bool(signal["is_code_audit_candidate"]):
            continue
        candidates.append(
            (
                int(signal["required_group_count"]),
                int(signal["optional_keyword_count"]),
                len(witness),
                claim_id,
                witness,
                signal,
            )
        )
    if not candidates:
        return None, set(), {}
    _, _, _, claim_id, witness, signal = max(candidates, key=lambda item: item[:4])
    return claim_id, witness, signal


def _validate_code_audit_materials(doc: dict[str, Any], candidate_specs: list[dict[str, Any]]) -> None:
    if any(bool((spec.get("meta") or {}).get("code_audit_signal", {}).get("is_code_audit_candidate")) for spec in candidate_specs):
        return
    graph_path = str(doc.get("source_graph") or doc.get("article_id") or "argument_graph")
    raise ValueError(
        "qa_mode='code_audit' requires a candidate subgraph with structured data or metrics plus "
        "a concrete operation such as extraction, recomputation, ranking, grouping, fitting, counting, or resampling. "
        f"No qualifying candidate was found in {graph_path}."
    )


def _candidate_identity(candidate: Any) -> tuple[str, tuple[str, ...]]:
    return (
        str(getattr(candidate, "claim_id", "") or ""),
        tuple(str(item) for item in getattr(candidate, "reference_ids", ()) or ()),
    )


def _candidate_claim_text_from_doc(doc: dict[str, Any], claim_id: str) -> str:
    for node in doc.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        if str(node.get("id") or "") != str(claim_id):
            continue
        return str(node.get("label") or node.get("derived_statement") or "").strip()
    return ""


def _reference_trace_entries(doc: dict[str, Any], reference_ids: list[str] | tuple[str, ...]) -> list[dict[str, str]]:
    nodes = {
        str(node.get("id") or ""): node
        for node in doc.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "")
    }
    entries: list[dict[str, str]] = []
    image_index = 0
    table_index = 0
    for idx, ref_id in enumerate(reference_ids, start=1):
        node = nodes.get(str(ref_id))
        ref_type = str((node or {}).get("type") or "").lower() if isinstance(node, dict) else ""
        if ref_type == "figure_ref":
            image_index += 1
            qa_id = f"image_{image_index}"
            fallback_label = f"Figure {image_index}"
        elif ref_type == "table_ref":
            table_index += 1
            qa_id = f"table_{table_index}"
            fallback_label = f"Table {table_index}"
        else:
            qa_id = f"reference_{idx}"
            fallback_label = f"selected reference {idx}"
        label = _reference_label(node) if isinstance(node, dict) else ""
        entries.append({"id": qa_id, "label": label or fallback_label})
    return entries


def _node_gate_summary(node: dict[str, Any], *, max_chars: int = 360) -> dict[str, str]:
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    text = " ".join(
        str(part or "")
        for part in (
            node.get("label"),
            node.get("derived_statement"),
            node.get("visual_evidence_text"),
            node.get("caption_text"),
            node.get("introduction"),
            attrs.get("citation"),
        )
        if str(part or "").strip()
    )
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    return {
        "id": str(node.get("id") or ""),
        "type": str(node.get("type") or ""),
        "text": text,
    }


def _witness_anchor_texts(
    doc: dict[str, Any],
    witness_node_ids: set[str] | frozenset[str] | tuple[str, ...],
    *,
    keywords: tuple[str, ...],
    max_items: int = 5,
    require_digit: bool = False,
) -> list[str]:
    nodes = {
        str(node.get("id") or ""): node
        for node in doc.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "")
    }
    anchors: list[str] = []
    seen: set[str] = set()
    for node_id in sorted(str(item) for item in witness_node_ids):
        node = nodes.get(node_id)
        if not isinstance(node, dict):
            continue
        if str(node.get("type") or "").lower() in {"figure_ref", "table_ref"}:
            continue
        text = str(node.get("label") or node.get("derived_statement") or "").strip()
        if not text:
            continue
        if require_digit and not re.search(r"\d", text):
            continue
        lowered = text.lower()
        if not any(keyword in lowered for keyword in keywords):
            continue
        compact = re.sub(r"\s+", " ", text)
        if len(compact) > 360:
            compact = compact[:357].rstrip() + "..."
        key = compact.lower()
        if key in seen:
            continue
        anchors.append(compact)
        seen.add(key)
        if len(anchors) >= max_items:
            break
    return anchors


def _paper_local_code_artifact(
    doc: dict[str, Any],
    candidate: Any,
    strict_signal: dict[str, Any],
    broad_signal: dict[str, Any],
) -> dict[str, Any]:
    nodes = {
        str(node.get("id") or ""): node
        for node in doc.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "")
    }
    witness_node_ids = set(getattr(candidate, "witness_node_ids", ()) or ())
    scoped_text = "\n".join(
        _node_text_for_mode(node)
        for node_id, node in nodes.items()
        if node_id in witness_node_ids
    )
    reference_types = [
        str((nodes.get(str(ref_id)) or {}).get("type") or "").lower()
        for ref_id in getattr(candidate, "reference_ids", ()) or ()
    ]
    grouped_hits = {
        "benchmark_or_metric": _dedupe_strings(
            [
                *_keyword_hits(scoped_text, _CODE_AUDIT_METRIC_KEYWORDS),
                *_keyword_hits(scoped_text, _PAPER_LOCAL_BENCHMARK_TERMS),
            ],
            max_items=8,
        ),
        "uncertainty_or_significance": _dedupe_strings(
            _keyword_hits(scoped_text, _PAPER_LOCAL_UNCERTAINTY_TERMS),
            max_items=8,
        ),
        "ranking_or_margin": _dedupe_strings(
            [
                *_keyword_hits(scoped_text, _CODE_AUDIT_COMPARISON_KEYWORDS),
                *_keyword_hits(scoped_text, _PAPER_LOCAL_RANKING_TERMS),
            ],
            max_items=8,
        ),
        "count_or_distribution": _dedupe_strings(
            _keyword_hits(scoped_text, _PAPER_LOCAL_COUNT_TERMS),
            max_items=8,
        ),
        "identifier_or_external_context": _dedupe_strings(
            [
                *_keyword_hits(scoped_text, _CODE_AUDIT_RETRIEVAL_KEYWORDS),
                *_explicit_retrieval_hits(scoped_text),
                *_keyword_hits(scoped_text, _CODE_AUDIT_WIDE_CONTEXT_KEYWORDS),
            ],
            max_items=8,
        ),
        "science_or_structure": _dedupe_strings(
            _keyword_hits(scoped_text, _CODE_AUDIT_WIDE_SCIENCE_KEYWORDS),
            max_items=8,
        ),
    }
    grouped_hits = {key: value for key, value in grouped_hits.items() if value}
    candidate_task_hints: list[str] = []
    expected_checks: list[str] = []
    if grouped_hits.get("benchmark_or_metric"):
        candidate_task_hints.append("benchmark or metric synthesis across multiple selected references")
        expected_checks.append("check whether the focal claim survives metric-by-metric or split-by-split comparison")
    if grouped_hits.get("ranking_or_margin"):
        candidate_task_hints.append("ranking or effect-size comparison rather than single-cell lookup")
        expected_checks.append("compute ranking stability, margins, or exceptions across compared methods or conditions")
    if grouped_hits.get("uncertainty_or_significance"):
        candidate_task_hints.append("uncertainty-aware or significance-aware comparison")
        expected_checks.append("inspect whether reported improvements remain persuasive after uncertainty or significance checks")
    if grouped_hits.get("count_or_distribution"):
        candidate_task_hints.append("count/distribution recomputation from selected paper-local evidence")
        expected_checks.append("recompute counts, ratios, or grouped distributions needed by the focal claim")
    if grouped_hits.get("identifier_or_external_context"):
        candidate_task_hints.append("external identifier or metadata verification as a supporting step")
        expected_checks.append("verify retrieved identifiers or metadata before using them to support the focal claim")
    if grouped_hits.get("science_or_structure"):
        candidate_task_hints.append("science-tool or structured-parameter comparison tied to the focal claim")
        expected_checks.append("parse scientific parameters, spectra, structures, or sequences before judging the focal claim")
    material_source = "paper_local_selected_references"
    if grouped_hits.get("identifier_or_external_context"):
        material_source = "paper_local_plus_external_context"
    return {
        "artifact_type": "paper_local_code_support_artifact",
        "material_source": material_source,
        "reference_type_summary": {
            "figure_reference_count": sum(1 for item in reference_types if item == "figure_ref"),
            "table_reference_count": sum(1 for item in reference_types if item == "table_ref"),
        },
        "code_operation_anchors": _witness_anchor_texts(
            doc,
            witness_node_ids,
            keywords=(
                _CODE_AUDIT_METRIC_KEYWORDS
                + _CODE_AUDIT_DATA_KEYWORDS
                + _CODE_AUDIT_METHOD_KEYWORDS
                + _CODE_AUDIT_OPERATION_KEYWORDS
            ),
        ),
        "numeric_audit_anchors": _witness_anchor_texts(
            doc,
            witness_node_ids,
            keywords=(
                "slope",
                "intercept",
                "fit",
                "error",
                "confidence",
                "auc",
                "accuracy",
                "f1",
                "rmse",
                "mae",
                "fold",
                "rank",
                "difference",
                "margin",
                "±",
                "%",
            ),
            require_digit=True,
        ),
        "structured_signal_groups": grouped_hits,
        "candidate_task_hints": _dedupe_strings(candidate_task_hints, max_items=8),
        "expected_checks": _dedupe_strings(expected_checks, max_items=8),
        "strict_code_signal": {
            "audit_profile": str(strict_signal.get("audit_profile") or ""),
            "is_code_audit_candidate": bool(strict_signal.get("is_code_audit_candidate")),
            "required_group_count": int(strict_signal.get("required_group_count") or 0),
        },
        "broad_code_signal": {
            "signal_score": int(broad_signal.get("signal_score") or 0),
            "strict_code_audit_candidate": bool(broad_signal.get("strict_code_audit_candidate")),
        },
        "source_policy": {
            "frozen_for_gate_review": True,
            "paper_local_summary_not_oracle": True,
            "supports_multidisciplinary_code_routing": True,
        },
    }


def _candidate_gate_payload(
    doc: dict[str, Any],
    candidate: Any,
    strict_signal: dict[str, Any],
    broad_signal: dict[str, Any],
) -> dict[str, Any]:
    nodes = {
        str(node.get("id") or ""): node
        for node in doc.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "")
    }
    reference_summaries = [
        _node_gate_summary(nodes[ref_id])
        for ref_id in getattr(candidate, "reference_ids", ()) or ()
        if ref_id in nodes
    ]
    witness_summaries: list[dict[str, str]] = []
    for node_id in sorted(getattr(candidate, "witness_node_ids", ()) or ()):
        node = nodes.get(str(node_id))
        if not isinstance(node, dict):
            continue
        if str(node.get("type") or "").lower() in {"figure_ref", "table_ref"}:
            continue
        witness_summaries.append(_node_gate_summary(node))
        if len(witness_summaries) >= 14:
            break
    return {
        "discipline": str(doc.get("discipline") or ""),
        "article_id": str(doc.get("article_id") or ""),
        "focal_claim_id": str(getattr(candidate, "claim_id", "") or ""),
        "focal_claim_text": _candidate_claim_text_from_doc(doc, str(getattr(candidate, "claim_id", "") or "")),
        "reference_count": int(getattr(candidate, "reference_count", 0) or 0),
        "dependency_depth": int(getattr(candidate, "dependency_depth", 0) or 0),
        "node_count": int(getattr(candidate, "node_count", 0) or 0),
        "selected_references": reference_summaries,
        "witness_nodes": witness_summaries,
        "paper_local_code_artifact": _paper_local_code_artifact(doc, candidate, strict_signal, broad_signal),
        "strict_code_signal": strict_signal,
        "broad_code_signal": broad_signal,
    }


def _enum_value(value: Any, allowed: set[str], fallback: str) -> str:
    normalized = str(value or "").strip().lower()
    return normalized if normalized in allowed else fallback


def _normalize_code_audit_llm_gate_review(data: dict[str, Any] | None) -> dict[str, Any]:
    payload = data if isinstance(data, dict) else {}
    review = {
        "keep_for_code_qa": bool(payload.get("keep_for_code_qa")),
        "code_necessity": _enum_value(payload.get("code_necessity"), {"essential", "useful", "incidental"}, "incidental"),
        "claim_relevance": _enum_value(payload.get("claim_relevance"), {"direct", "partial", "weak"}, "weak"),
        "visible_only_sufficiency": _enum_value(
            payload.get("visible_only_sufficiency"),
            {"sufficient", "needs_computation", "needs_external_context", "insufficient"},
            "insufficient",
        ),
        "leakage_risk": _enum_value(payload.get("leakage_risk"), {"low", "medium", "high"}, "high"),
        "suggested_tool_families": _dedupe_strings(payload.get("suggested_tool_families") or [], max_items=8),
        "required_inputs": _dedupe_strings(payload.get("required_inputs") or [], max_items=8),
        "expected_operations": _dedupe_strings(payload.get("expected_operations") or [], max_items=8),
        "why_not_visible_only": str(payload.get("why_not_visible_only") or "").strip(),
        "risk_flags": _dedupe_strings(payload.get("risk_flags") or [], max_items=8),
        "reason": str(payload.get("reason") or "").strip(),
    }
    review["gate_passed"] = _code_audit_llm_gate_accepts(review)
    return review


def _code_audit_llm_gate_accepts(review: dict[str, Any]) -> bool:
    return (
        bool(review.get("keep_for_code_qa"))
        and str(review.get("code_necessity") or "") in {"essential", "useful"}
        and str(review.get("claim_relevance") or "") == "direct"
        and str(review.get("visible_only_sufficiency") or "") in {"needs_computation", "needs_external_context"}
        and str(review.get("leakage_risk") or "") != "high"
    )


def _code_audit_gate_error_review(exc: Exception) -> dict[str, Any]:
    return {
        "keep_for_code_qa": False,
        "code_necessity": "incidental",
        "claim_relevance": "weak",
        "visible_only_sufficiency": "insufficient",
        "leakage_risk": "high",
        "suggested_tool_families": [],
        "required_inputs": [],
        "expected_operations": [],
        "why_not_visible_only": "",
        "risk_flags": ["llm_gate_error"],
        "reason": f"LLM gate failed: {exc}",
        "gate_passed": False,
        "error": str(exc),
    }


def _normalize_science_tool_gate_review(data: dict[str, Any] | None) -> dict[str, Any]:
    payload = data if isinstance(data, dict) else {}
    review = {
        "review_status": _enum_value(payload.get("review_status"), {"completed", "error"}, "completed"),
        "keep_for_science_tool_qa": bool(payload.get("keep_for_science_tool_qa")),
        "science_tool_necessity": _enum_value(
            payload.get("science_tool_necessity"),
            {"essential", "useful", "incidental"},
            "incidental",
        ),
        "claim_relevance": _enum_value(payload.get("claim_relevance"), {"direct", "partial", "weak"}, "weak"),
        "tool_reasoning_role": _enum_value(
            payload.get("tool_reasoning_role"),
            {
                "essential_intermediate",
                "execution_enabling_retrieval",
                "supporting_intermediate",
                "optional_metadata",
                "detached",
            },
            "detached",
        ),
        "subgraph_integration": _enum_value(
            payload.get("subgraph_integration"),
            {"central", "connected", "weak", "local_tool_only"},
            "weak",
        ),
        "tool_input_status": _enum_value(
            payload.get("tool_input_status"),
            {"paper_local", "retrieval_needed", "missing"},
            "missing",
        ),
        "expected_artifact_strength": _enum_value(
            payload.get("expected_artifact_strength"),
            {"strong", "medium", "weak"},
            "weak",
        ),
        "leakage_risk": _enum_value(payload.get("leakage_risk"), {"low", "medium", "high"}, "high"),
        "tool_family": _enum_value(
            payload.get("tool_family"),
            {
                "molecular_chemistry",
                "sequence_biology",
                "materials_chemistry",
                "spectroscopy",
                "astronomy",
                "mixed_science",
            },
            "mixed_science",
        ),
        "required_inputs": _dedupe_strings(payload.get("required_inputs") or [], max_items=8),
        "expected_operations": _dedupe_strings(payload.get("expected_operations") or [], max_items=8),
        "expected_tool_outputs": _dedupe_strings(payload.get("expected_tool_outputs") or [], max_items=8),
        "tool_dependent_intermediate_conclusion": str(
            payload.get("tool_dependent_intermediate_conclusion") or ""
        ).strip(),
        "bridge_to_claim": str(payload.get("bridge_to_claim") or "").strip(),
        "why_science_tool_needed": str(payload.get("why_science_tool_needed") or "").strip(),
        "risk_flags": _dedupe_strings(payload.get("risk_flags") or [], max_items=8),
        "reason": str(payload.get("reason") or "").strip(),
    }
    review["gate_passed"] = _science_tool_gate_accepts(review)
    return review


def _science_tool_gate_accepts(review: dict[str, Any]) -> bool:
    return (
        str(review.get("science_tool_necessity") or "") in {"essential", "useful"}
        and str(review.get("claim_relevance") or "") == "direct"
        and str(review.get("tool_reasoning_role") or "")
        in {"essential_intermediate", "execution_enabling_retrieval", "supporting_intermediate"}
        and str(review.get("subgraph_integration") or "") in {"central", "connected"}
        and str(review.get("tool_input_status") or "") in {"paper_local", "retrieval_needed"}
        and str(review.get("expected_artifact_strength") or "") in {"strong", "medium"}
        and str(review.get("leakage_risk") or "") != "high"
        and bool(str(review.get("tool_dependent_intermediate_conclusion") or "").strip())
        and bool(str(review.get("bridge_to_claim") or "").strip())
    )


def _science_tool_gate_error_review(exc: Exception) -> dict[str, Any]:
    return {
        "review_status": "error",
        "keep_for_science_tool_qa": False,
        "science_tool_necessity": "incidental",
        "claim_relevance": "weak",
        "tool_reasoning_role": "detached",
        "subgraph_integration": "weak",
        "tool_input_status": "missing",
        "expected_artifact_strength": "weak",
        "leakage_risk": "high",
        "tool_family": "mixed_science",
        "required_inputs": [],
        "expected_operations": [],
        "expected_tool_outputs": [],
        "tool_dependent_intermediate_conclusion": "",
        "bridge_to_claim": "",
        "why_science_tool_needed": "",
        "risk_flags": ["science_tool_gate_error"],
        "reason": f"Science-tool gate failed: {exc}",
        "gate_passed": False,
        "error": str(exc),
    }


def _science_tool_gate_payload(
    doc: dict[str, Any],
    candidate: Any,
    science_signal: dict[str, Any],
) -> dict[str, Any]:
    strict_signal = _code_audit_candidate_signal(doc, set(getattr(candidate, "witness_node_ids", ()) or ()))
    broad_signal = _code_audit_broad_candidate_signal(
        doc,
        set(getattr(candidate, "witness_node_ids", ()) or ()),
        strict_signal=strict_signal,
    )
    payload = _candidate_gate_payload(doc, candidate, strict_signal, broad_signal)
    payload["science_tool_signal"] = deepcopy(science_signal)
    payload["science_tool_focus"] = _science_tool_focus_payload(doc, candidate, science_signal)
    return payload


def _review_science_tool_candidate_with_llm(
    doc: dict[str, Any],
    candidate: Any,
    science_signal: dict[str, Any],
    *,
    model: str | None,
) -> dict[str, Any]:
    payload = {
        "instruction": (
            "Review whether this already-sampled claim-witness candidate should be routed to science-tool QA. "
            "Keep candidates when a real scientific Python tool is necessary for a key intermediate conclusion in the candidate's "
            "reasoning chain, even if the tool output does not by itself decide the focal/final claim. "
            "The tool-dependent intermediate conclusion must be central or connected to the selected claim-witness subgraph and "
            "the final question must still ask about the focal/final claim using all selected references. "
            "Reject ordinary table ranking, benchmark aggregation, local visual comparison, and retrieval-only candidates. "
            "Also reject identifier lookup that only supplies optional names, metadata, or context. "
            "The candidate must have concrete tool inputs such as molecular identifiers, SMILES/InChI/CID, protein/sequence accessions, "
            "material formulas/CIF/RRUFF/spectrum context, SDSS/Gaia identifiers, coordinates, or spectrum text/peak data. "
            "Retrieval can be accepted only when it enables executable frozen artifacts, such as spectra, structures, sequences, "
            "coordinates, or molecular records needed for a tool-derived intermediate conclusion. "
            "When the overall candidate mixes ordinary metric/table evidence with a more localized science-tool sub-claim, "
            "use candidate.science_tool_focus as the primary routing evidence: especially executable_targets, "
            "tool_linked_witness_nodes, claim_chain_nodes, and tool_linked_reference_snippets. "
            "Do not reject solely because the overall candidate also contains benchmark or performance comparison material if those "
            "localized tool-linked nodes still support an auditable intermediate conclusion that bridges back to the focal claim. "
            "Scientific tools and web retrieval may only be supporting reasoning steps; do not invent final answers or oracle values. "
            "Use tool_reasoning_role='essential_intermediate' when paper-local inputs are enough for the tool step, "
            "'execution_enabling_retrieval' when retrieval is required to obtain executable inputs before tool execution, "
            "or 'supporting_intermediate' when the frozen tool result provides auditable supporting evidence for a linked "
            "intermediate step without by itself deciding the focal claim. "
            "Use subgraph_integration='central' or 'connected' only when the tool-dependent intermediate conclusion feeds back into "
            "the focal/final claim, not when it is a detached local tool exercise. "
            "Always provide bridge_to_claim as one concrete sentence explaining how the frozen tool-derived intermediate conclusion "
            "supports, qualifies, or constrains the focal/final claim in the selected multi-reference subgraph. "
            "Name high-level tool families and expected outputs, not package names or provider APIs for the question stem."
        ),
        "candidate": _science_tool_gate_payload(doc, candidate, science_signal),
    }
    llm = build_llm(model or TEXT_MODEL, 0)
    messages = [
        SystemMessage(content="You are a strict router for science-tool QA candidates."),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
    ]
    try:
        try:
            structured = invoke_structured_llm(
                llm,
                _SCIENCE_TOOL_GATE_SCHEMA,
                messages,
                agent="scimmr.construction.science_tool_gate_structured",
                method="json_schema",
                strict=True,
            )
            parsed = structured.get("parsed")
            if not isinstance(parsed, dict):
                parsed = extract_json_object(str(structured.get("raw_text") or ""))
        except Exception as structured_exc:
            logger.warning(
                "science-tool LLM gate structured call failed for candidate %s; falling back to text JSON: %s",
                getattr(candidate, "claim_id", ""),
                structured_exc,
            )
            fallback_messages = [
                *messages,
                HumanMessage(content="Return exactly one valid JSON object matching the requested schema."),
            ]
            parsed = extract_json_object(message_text(invoke_llm(llm, fallback_messages)))
        return _normalize_science_tool_gate_review(parsed if isinstance(parsed, dict) else {})
    except Exception as exc:
        logger.warning("science-tool LLM gate failed for candidate %s: %s", getattr(candidate, "claim_id", ""), exc)
        return _science_tool_gate_error_review(exc)


def _review_code_audit_candidate_with_llm(
    doc: dict[str, Any],
    candidate: Any,
    strict_signal: dict[str, Any],
    broad_signal: dict[str, Any],
    *,
    model: str | None,
) -> dict[str, Any]:
    payload = {
        "instruction": (
            "Review whether this already-sampled claim-witness candidate should be routed to code-aware QA. "
            "The final question must still ask about the focal/final claim and use all selected references. "
            "Code, scientific tools, or search may only be a supporting verification step. "
            "Use both the selected-reference summaries and the frozen paper-local code artifact summary. "
            "Keep the candidate only if the tool-derived result would materially help decide the focal claim and "
            "the selected figures/tables alone are not sufficient by direct visual reading. "
            "For table-heavy benchmark, biology, or chemistry candidates, code can still be useful when the focal claim "
            "depends on multi-reference synthesis, ranking stability across metrics or subsets, margin/effect-size checks, "
            "uncertainty-aware comparison, count/distribution recomputation, or identifier/metadata verification tied back "
            "to the selected references. "
            "Reject if the tool/search step is incidental, merely possible, retrieval-only, local-table-only, "
            "or weakly related to the focal claim; but do not reject solely because values are visible if the frozen artifact "
            "shows a real cross-reference computation or verification step that could change confidence in the focal claim. "
            "Suggest high-level tool families and operations, not exact package APIs or final oracle values. "
            "Do not invent numeric results, external facts, or final answers."
        ),
        "candidate": _candidate_gate_payload(doc, candidate, strict_signal, broad_signal),
    }
    llm = build_llm(model or TEXT_MODEL, 0)
    messages = [
        SystemMessage(content="You are a strict router for scientific code-aware QA candidates."),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
    ]
    try:
        try:
            structured = invoke_structured_llm(
                llm,
                _CODE_AUDIT_LLM_GATE_SCHEMA,
                messages,
                agent="scimmr.construction.code_audit_llm_gate_structured",
                method="json_schema",
                strict=True,
            )
            parsed = structured.get("parsed")
            if not isinstance(parsed, dict):
                parsed = extract_json_object(str(structured.get("raw_text") or ""))
        except Exception as structured_exc:
            logger.warning(
                "code-audit LLM gate structured call failed for candidate %s; falling back to text JSON: %s",
                getattr(candidate, "claim_id", ""),
                structured_exc,
            )
            fallback_messages = [
                *messages,
                HumanMessage(
                    content=(
                        "Return exactly one valid JSON object with the schema fields listed in the instruction. "
                        "Do not use markdown or explanatory text."
                    )
                ),
            ]
            raw_reply = invoke_llm(
                llm,
                fallback_messages,
                agent="scimmr.construction.code_audit_llm_gate",
            )
            parsed = extract_json_object(message_text(raw_reply))
        return _normalize_code_audit_llm_gate_review(parsed)
    except Exception as exc:
        logger.warning("code-audit LLM gate failed for candidate %s: %s", getattr(candidate, "claim_id", ""), exc)
        return _code_audit_gate_error_review(exc)


def _audit_profile_from_llm_gate(review: dict[str, Any], fallback: str) -> str:
    text = " ".join(
        [
            " ".join(str(item) for item in review.get("suggested_tool_families") or []),
            " ".join(str(item) for item in review.get("required_inputs") or []),
            " ".join(str(item) for item in review.get("expected_operations") or []),
            str(review.get("reason") or ""),
        ]
    ).lower()
    if any(term in text for term in ("molecular", "compound", "smiles", "inchi", "fingerprint", "descriptor")):
        return "molecular_identifier_audit"
    if any(term in text for term in ("sequence", "protein", "gene", "motif", "accession", "fasta")):
        return "sequence_identifier_audit"
    if any(term in text for term in ("spectrum", "spectral", "raman", "peak", "phase", "crystal", "structure", "cif")):
        return "material_spectrum_retrieval_audit"
    if any(term in text for term in ("redshift", "parallax", "catalog", "cosmology", "astrometry")):
        return "physics_parameter_audit"
    if any(term in text for term in ("fit", "regression", "slope", "intercept", "uncertainty")):
        return "regression_or_qsar_audit"
    if any(term in text for term in ("metric", "benchmark", "ranking", "performance")):
        return "predictive_performance_audit"
    if "search" in text or "external" in text or "identifier" in text:
        return "external_retrieval_audit"
    return fallback or "code_operation_audit"


def _code_audit_signal_with_llm_gate(
    strict_signal: dict[str, Any],
    broad_signal: dict[str, Any],
    review: dict[str, Any],
) -> dict[str, Any]:
    accepted = _code_audit_llm_gate_accepts(review)
    signal = deepcopy(strict_signal)
    signal["is_code_audit_candidate"] = accepted
    signal["llm_gate_enabled"] = True
    signal["llm_gate_passed"] = accepted
    signal["llm_gate_promoted"] = bool(accepted and not strict_signal.get("is_code_audit_candidate"))
    signal["code_audit_llm_gate"] = deepcopy(review)
    signal["broad_code_audit_signal"] = deepcopy(broad_signal)
    signal["suggested_tool_families"] = _dedupe_strings(review.get("suggested_tool_families") or [], max_items=8)
    signal["required_tool_inputs"] = _dedupe_strings(review.get("required_inputs") or [], max_items=8)
    signal["llm_expected_operations"] = _dedupe_strings(review.get("expected_operations") or [], max_items=8)
    if accepted:
        signal["audit_profile"] = _audit_profile_from_llm_gate(review, str(signal.get("audit_profile") or ""))
    return signal


def _code_audit_gate_review_limit(*, main_sample_count: int, requested_max: int) -> int:
    if main_sample_count <= 0 or requested_max <= 0:
        return 0
    return min(int(requested_max), int(main_sample_count))


def _code_audit_gate_output_limit(*, main_sample_count: int) -> int:
    if main_sample_count <= 0:
        return 0
    return int(main_sample_count) // 2


def _code_audit_gate_selection_sort_key(
    item: tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]],
) -> tuple[int, int, int, int, int, int, int, str]:
    candidate, strict_signal, broad_signal, gated_signal = item
    review = gated_signal.get("code_audit_llm_gate") if isinstance(gated_signal.get("code_audit_llm_gate"), dict) else {}
    necessity_rank = {"essential": 2, "useful": 1}.get(str(review.get("code_necessity") or ""), 0)
    visible_rank = {
        "needs_computation": 2,
        "needs_external_context": 1,
    }.get(str(review.get("visible_only_sufficiency") or ""), 0)
    leakage_rank = {"low": 2, "medium": 1}.get(str(review.get("leakage_risk") or ""), 0)
    return (
        necessity_rank,
        visible_rank,
        leakage_rank,
        int(bool(strict_signal.get("is_code_audit_candidate"))),
        int(broad_signal.get("signal_score") or 0),
        int(getattr(candidate, "dependency_depth", 0)),
        int(getattr(candidate, "reference_count", 0)),
        str(getattr(candidate, "claim_id", "")),
    )


def _select_mixed_candidates_with_llm_gate(
    doc: dict[str, Any],
    *,
    ref_count_min: int,
    ref_count_max: int,
    max_gate_candidates: int,
    max_output_candidates: int,
    model: str | None,
) -> tuple[
    list[Any],
    dict[tuple[str, tuple[str, ...]], dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    main_candidates = select_diverse_claim_witness_candidates(
        doc,
        ref_count_min=ref_count_min,
        ref_count_max=ref_count_max,
        max_candidates=max_output_candidates,
    )
    review_limit = _code_audit_gate_review_limit(
        main_sample_count=len(main_candidates),
        requested_max=max(0, int(max_gate_candidates)),
    )
    review_items: list[tuple[Any, dict[str, Any], dict[str, Any]]] = []
    for candidate in main_candidates:
        if len(review_items) >= review_limit:
            break
        strict_signal = _code_audit_candidate_signal(doc, set(candidate.witness_node_ids))
        broad_signal = _code_audit_broad_candidate_signal(
            doc,
            set(candidate.witness_node_ids),
            strict_signal=strict_signal,
        )
        if bool(broad_signal.get("is_broad_code_audit_candidate")):
            review_items.append((candidate, strict_signal, broad_signal))

    gated_meta: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    gate_trace: list[dict[str, Any]] = []
    accepted: list[tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for candidate, strict_signal, broad_signal in review_items:
        review = _review_code_audit_candidate_with_llm(
            doc,
            candidate,
            strict_signal,
            broad_signal,
            model=model,
        )
        gated_signal = _code_audit_signal_with_llm_gate(strict_signal, broad_signal, review)
        key = _candidate_identity(candidate)
        gated_meta[key] = {
            "code_audit_signal": gated_signal,
            "code_audit_broad_signal": broad_signal,
            "code_audit_llm_gate": review,
        }
        gate_trace.append(
            {
                "claim_id": str(candidate.claim_id),
                "reference_count": int(candidate.reference_count),
                "references": _reference_trace_entries(doc, list(candidate.reference_ids)),
                "strict_code_audit_candidate": bool(strict_signal.get("is_code_audit_candidate")),
                "broad_signal_score": int(broad_signal.get("signal_score") or 0),
                "gate_passed": bool(gated_signal.get("llm_gate_passed")),
                "review": deepcopy(review),
            }
        )
        if bool(gated_signal.get("is_code_audit_candidate")):
            accepted.append((candidate, strict_signal, broad_signal, gated_signal))

    selected: list[Any] = []
    selected_keys: set[tuple[str, tuple[str, ...]]] = set()
    output_limit = _code_audit_gate_output_limit(main_sample_count=len(main_candidates))
    sorted_accepted = sorted(accepted, key=_code_audit_gate_selection_sort_key, reverse=True)
    for candidate, _, _, _ in sorted_accepted:
        key = _candidate_identity(candidate)
        if key in selected_keys:
            continue
        selected.append(candidate)
        selected_keys.add(key)
        if len(selected) >= min(max_output_candidates, output_limit):
            break
    selected_key_set = {_candidate_identity(candidate) for candidate in selected}
    for item in gate_trace:
        item["selected_for_code_qa"] = False
        for candidate in selected:
            if str(item.get("claim_id") or "") == str(candidate.claim_id):
                item["selected_for_code_qa"] = _candidate_identity(candidate) in selected_key_set
                break
    gate_run_meta = {
        "candidate_source": "main_select_diverse_claim_witness_candidates",
        "main_sampled_candidate_count": len(main_candidates),
        "rule_recall_limit": review_limit,
        "rule_recalled_candidate_count": len(review_items),
        "final_code_qa_limit": output_limit,
        "selected_code_qa_candidate_count": len(selected),
        "ordinary_fallback_enabled": False,
    }
    return selected, gated_meta, gate_trace, gate_run_meta


def _audit_profile_from_science_tool_family(tool_family: str, fallback: str) -> str:
    if tool_family == "molecular_chemistry":
        return "molecular_identifier_audit"
    if tool_family == "sequence_biology":
        return "sequence_identifier_audit"
    if tool_family in {"materials_chemistry", "spectroscopy"}:
        return "material_spectrum_retrieval_audit"
    if tool_family == "astronomy":
        return "physics_parameter_audit"
    return fallback or "code_operation_audit"


def _code_audit_signal_with_science_tool_gate(
    strict_signal: dict[str, Any],
    science_signal: dict[str, Any],
    review: dict[str, Any],
) -> dict[str, Any]:
    accepted = _science_tool_gate_accepts(review)
    signal = deepcopy(strict_signal)
    signal["is_code_audit_candidate"] = accepted
    signal["science_tool_audit"] = True
    signal["science_tool_gate_enabled"] = True
    signal["science_tool_gate_passed"] = accepted
    signal["science_tool_gate_promoted"] = bool(accepted and not strict_signal.get("is_code_audit_candidate"))
    signal["science_tool_gate_review"] = deepcopy(review)
    signal["science_tool_signal"] = deepcopy(science_signal)
    signal["suggested_tool_families"] = _dedupe_strings([str(review.get("tool_family") or "")], max_items=8)
    signal["required_tool_inputs"] = _dedupe_strings(review.get("required_inputs") or [], max_items=8)
    signal["llm_expected_operations"] = _dedupe_strings(review.get("expected_operations") or [], max_items=8)
    signal["expected_tool_outputs"] = _dedupe_strings(review.get("expected_tool_outputs") or [], max_items=8)
    signal["tool_reasoning_role"] = str(review.get("tool_reasoning_role") or "")
    signal["subgraph_integration"] = str(review.get("subgraph_integration") or "")
    signal["tool_dependent_intermediate_conclusion"] = str(
        review.get("tool_dependent_intermediate_conclusion") or ""
    ).strip()
    signal["bridge_to_claim"] = str(review.get("bridge_to_claim") or "").strip()
    if accepted:
        signal["audit_profile"] = _audit_profile_from_science_tool_family(
            str(review.get("tool_family") or ""),
            str(signal.get("audit_profile") or ""),
        )
    return signal


def _science_tool_gate_selection_sort_key(
    item: tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]],
) -> tuple[int, int, int, int, int, int, int, int, int, str]:
    candidate, strict_signal, science_signal, gated_signal = item
    review = gated_signal.get("science_tool_gate_review") if isinstance(gated_signal.get("science_tool_gate_review"), dict) else {}
    necessity_rank = {"essential": 2, "useful": 1}.get(str(review.get("science_tool_necessity") or ""), 0)
    role_rank = {
        "essential_intermediate": 3,
        "execution_enabling_retrieval": 2,
        "supporting_intermediate": 1,
    }.get(str(review.get("tool_reasoning_role") or ""), 0)
    integration_rank = {
        "central": 2,
        "connected": 1,
    }.get(str(review.get("subgraph_integration") or ""), 0)
    input_rank = {"paper_local": 2, "retrieval_needed": 1}.get(str(review.get("tool_input_status") or ""), 0)
    strength_rank = {"strong": 2, "medium": 1}.get(str(review.get("expected_artifact_strength") or ""), 0)
    leakage_rank = {"low": 2, "medium": 1}.get(str(review.get("leakage_risk") or ""), 0)
    return (
        necessity_rank,
        role_rank,
        integration_rank,
        strength_rank,
        input_rank,
        leakage_rank,
        int(science_signal.get("signal_score") or 0),
        int(bool(strict_signal.get("is_code_audit_candidate"))),
        int(getattr(candidate, "dependency_depth", 0)),
        str(getattr(candidate, "claim_id", "")),
    )


def _select_mixed_candidates_with_science_tool_gate(
    doc: dict[str, Any],
    *,
    ref_count_min: int,
    ref_count_max: int,
    max_gate_candidates: int,
    max_output_candidates: int,
    model: str | None,
) -> tuple[
    list[Any],
    dict[tuple[str, tuple[str, ...]], dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    main_candidates = select_diverse_claim_witness_candidates(
        doc,
        ref_count_min=ref_count_min,
        ref_count_max=ref_count_max,
        max_candidates=max_output_candidates,
    )
    all_candidates = enumerate_claim_witness_candidates(
        doc,
        ref_count_min=ref_count_min,
        ref_count_max=ref_count_max,
    )
    review_limit = _code_audit_gate_review_limit(
        main_sample_count=len(main_candidates),
        requested_max=max(0, int(max_gate_candidates)),
    )
    review_item_map: dict[tuple[str, tuple[str, ...]], tuple[Any, dict[str, Any], dict[str, Any], str]] = {}
    schema_only_filtered_count = 0
    main_strong_count = 0
    for candidate in main_candidates:
        science_signal = _science_tool_candidate_signal(
            doc,
            set(candidate.witness_node_ids),
            claim_id=str(candidate.claim_id),
            reference_ids=candidate.reference_ids,
        )
        if int(science_signal.get("schema_only_count") or 0) > 0 and not bool(science_signal.get("is_science_tool_candidate")):
            schema_only_filtered_count += 1
        if not bool(science_signal.get("is_science_tool_candidate")):
            continue
        main_strong_count += 1
        strict_signal = _code_audit_candidate_signal(doc, set(candidate.witness_node_ids))
        review_item_map[_candidate_identity(candidate)] = (candidate, strict_signal, science_signal, "main_sample")
    if len(review_item_map) < review_limit:
        for candidate, science_signal in sorted(
            [
                (
                    candidate,
                    _science_tool_candidate_signal(
                        doc,
                        set(candidate.witness_node_ids),
                        claim_id=str(candidate.claim_id),
                        reference_ids=candidate.reference_ids,
                    ),
                )
                for candidate in all_candidates
                if int(getattr(candidate, "reference_count", 0) or 0) >= 2
            ],
            key=_science_tool_candidate_sort_key,
            reverse=True,
        ):
            if len(review_item_map) >= review_limit:
                break
            if int(science_signal.get("schema_only_count") or 0) > 0 and not bool(science_signal.get("is_science_tool_candidate")):
                key = _candidate_identity(candidate)
                if key not in review_item_map:
                    schema_only_filtered_count += 1
            if not bool(science_signal.get("is_science_tool_candidate")):
                continue
            key = _candidate_identity(candidate)
            if key in review_item_map:
                continue
            strict_signal = _code_audit_candidate_signal(doc, set(candidate.witness_node_ids))
            review_item_map[key] = (candidate, strict_signal, science_signal, "broad_enumeration_rescue")
    review_items = list(review_item_map.values())

    gated_meta: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    gate_trace: list[dict[str, Any]] = []
    accepted: list[tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for candidate, strict_signal, science_signal, candidate_source in review_items:
        review = _review_science_tool_candidate_with_llm(
            doc,
            candidate,
            science_signal,
            model=model,
        )
        normalized_status = str(review.get("review_status") or "").strip().lower()
        if normalized_status not in {"completed", "error"}:
            normalized_status = "error" if review.get("error") else "completed"
        gated_signal = _code_audit_signal_with_science_tool_gate(strict_signal, science_signal, review)
        key = _candidate_identity(candidate)
        gated_meta[key] = {
            "code_audit_signal": gated_signal,
            "science_tool_signal": science_signal,
            "science_tool_gate": review,
            "candidate_source": candidate_source,
        }
        gate_trace.append(
            {
                "claim_id": str(candidate.claim_id),
                "candidate_source": candidate_source,
                "reference_count": int(candidate.reference_count),
                "references": _reference_trace_entries(doc, list(candidate.reference_ids)),
                "science_tool_target_count": int(science_signal.get("target_count") or 0),
                "science_tool_target_types": deepcopy(science_signal.get("target_types") or []),
                "signal_tier": str(science_signal.get("signal_tier") or ""),
                "executable_strong_count": int(science_signal.get("executable_strong_count") or 0),
                "schema_only_count": int(science_signal.get("schema_only_count") or 0),
                "target_provenance_summary": deepcopy(science_signal.get("target_provenance") or []),
                "target_supporting_excerpt": str(science_signal.get("target_supporting_excerpt") or ""),
                "tool_family": str(review.get("tool_family") or science_signal.get("tool_family") or ""),
                "review_status": normalized_status,
                "tool_reasoning_role": str(review.get("tool_reasoning_role") or ""),
                "subgraph_integration": str(review.get("subgraph_integration") or ""),
                "tool_dependent_intermediate_conclusion": str(
                    review.get("tool_dependent_intermediate_conclusion") or ""
                ).strip(),
                "bridge_to_claim": str(review.get("bridge_to_claim") or "").strip(),
                "gate_passed": bool(gated_signal.get("science_tool_gate_passed")),
                "review": deepcopy(review),
            }
        )
        if bool(gated_signal.get("is_code_audit_candidate")):
            accepted.append((candidate, strict_signal, science_signal, gated_signal))

    selected: list[Any] = []
    selected_keys: set[tuple[str, tuple[str, ...]]] = set()
    output_limit = _code_audit_gate_output_limit(main_sample_count=len(main_candidates))
    for candidate, _, _, _ in sorted(accepted, key=_science_tool_gate_selection_sort_key, reverse=True):
        key = _candidate_identity(candidate)
        if key in selected_keys:
            continue
        selected.append(candidate)
        selected_keys.add(key)
        if len(selected) >= min(max_output_candidates, output_limit):
            break
    selected_key_set = {_candidate_identity(candidate) for candidate in selected}
    for item in gate_trace:
        item["selected_for_science_tool_qa"] = False
        item["selected_for_code_qa"] = False
        for candidate in selected:
            if str(item.get("claim_id") or "") == str(candidate.claim_id):
                selected_flag = _candidate_identity(candidate) in selected_key_set
                item["selected_for_science_tool_qa"] = selected_flag
                item["selected_for_code_qa"] = selected_flag
                break
    gate_run_meta = {
        "candidate_source": "broad_enumeration_rescue"
        if any(source == "broad_enumeration_rescue" for _, _, _, source in review_items)
        else "main_sample",
        "main_sampled_candidate_count": len(main_candidates),
        "rule_recall_limit": review_limit,
        "rule_recalled_candidate_count": len(review_items),
        "strong_executable_candidate_count": len(review_items),
        "schema_only_filtered_candidate_count": schema_only_filtered_count,
        "augmented_candidate_review_count": sum(
            1 for _, _, _, source in review_items if source == "broad_enumeration_rescue"
        ),
        "final_code_qa_limit": output_limit,
        "selected_code_qa_candidate_count": len(selected),
        "selected_science_tool_qa_candidate_count": len(selected),
        "ordinary_fallback_enabled": False,
    }
    return selected, gated_meta, gate_trace, gate_run_meta


def _candidate_science_text(candidate: dict[str, Any]) -> str:
    subgraph = candidate.get("subgraph") if isinstance(candidate.get("subgraph"), dict) else {}
    nodes = subgraph.get("nodes") if isinstance(subgraph.get("nodes"), list) else []
    graph_text = "\n".join(_node_text_for_science_tool(node) for node in nodes if isinstance(node, dict))
    raw_reference_text = reference_source_text_for_nodes(
        [
            node
            for node in nodes
            if isinstance(node, dict) and str(node.get("type") or "") in {"figure_ref", "table_ref"}
        ]
    )
    return "\n".join(piece for piece in (graph_text, raw_reference_text) if piece)


def _science_targets_for_candidate(candidate: dict[str, Any], *, max_targets: int) -> list[RetrievalTarget]:
    text = _candidate_science_text(candidate)
    targets = extract_retrieval_targets_from_text(
        text,
        discipline=str(candidate.get("discipline") or ""),
        required_for=str(candidate.get("focal_claim_id") or ""),
        max_targets=max_targets,
    )
    return [target for target in targets if str(target.target_type or "") in _SCIENCE_TOOL_TARGET_TYPES]


def _build_science_tool_plan_artifact(
    candidate: dict[str, Any],
    targets: list[RetrievalTarget],
) -> dict[str, Any]:
    signal = (candidate.get("candidate_selection") or {}).get("code_audit_signal")
    signal = signal if isinstance(signal, dict) else {}
    review = signal.get("science_tool_gate_review") if isinstance(signal.get("science_tool_gate_review"), dict) else {}
    return {
        "artifact_type": "science_tool_plan_artifact",
        "claim_id": str(candidate.get("focal_claim_id") or ""),
        "tool_family": str(review.get("tool_family") or _science_tool_family_from_targets(targets)),
        "tool_reasoning_role": str(review.get("tool_reasoning_role") or ""),
        "subgraph_integration": str(review.get("subgraph_integration") or ""),
        "tool_dependent_intermediate_conclusion": str(
            review.get("tool_dependent_intermediate_conclusion") or ""
        ).strip(),
        "bridge_to_claim": str(review.get("bridge_to_claim") or "").strip(),
        "tool_input_status": str(review.get("tool_input_status") or ""),
        "expected_artifact_strength": str(review.get("expected_artifact_strength") or ""),
        "retrieval_targets": [asdict(target) for target in targets],
        "required_inputs": _dedupe_strings(review.get("required_inputs") or [], max_items=8),
        "expected_operations": _dedupe_strings(review.get("expected_operations") or [], max_items=8),
        "expected_tool_outputs": _dedupe_strings(review.get("expected_tool_outputs") or [], max_items=8),
        "source_policy": {
            "frozen_before_qa_generation": True,
            "tool_outputs_required_for_science_tool_qa": True,
            "still_supporting_final_claim": True,
        },
    }


def _science_result_strength(result: dict[str, Any]) -> str:
    if result.get("status") != "ok":
        return "none"
    family = str(result.get("tool_family") or "")
    operation = str(result.get("operation") or "")
    if family in {"molecular_chemistry", "sequence_biology", "astronomy"}:
        return "strong"
    if family == "spectroscopy" and operation != "rruff_context_links":
        return "strong"
    if family in {"materials_chemistry", "spectroscopy"}:
        return "medium"
    return "weak"


def _science_result_matches_plan(result: dict[str, Any], plan_artifact: dict[str, Any]) -> bool:
    if result.get("status") != "ok":
        return False
    planned_family = str(plan_artifact.get("tool_family") or "")
    family = str(result.get("tool_family") or "")
    operation = str(result.get("operation") or "")
    if planned_family == "mixed_science":
        return operation != "rruff_context_links"
    if planned_family == "spectroscopy":
        return family == "spectroscopy" and operation != "rruff_context_links"
    return bool(planned_family and family == planned_family)


def _science_tool_artifact_review(
    science_artifact: dict[str, Any],
    *,
    plan_artifact: dict[str, Any] | None = None,
) -> dict[str, Any]:
    all_results = [
        result
        for candidate in science_artifact.get("candidates") or []
        if isinstance(candidate, dict)
        for result in candidate.get("science_results") or []
        if isinstance(result, dict)
    ]
    ok_results = [result for result in all_results if result.get("status") == "ok"]
    plan = plan_artifact if isinstance(plan_artifact, dict) else {}
    plan_matched_ok_results = [
        result
        for result in ok_results
        if not plan or _science_result_matches_plan(result, plan)
    ]
    strengths = [_science_result_strength(result) for result in ok_results]
    if "strong" in strengths:
        strength = "strong"
    elif "medium" in strengths:
        strength = "medium"
    elif ok_results:
        strength = "weak"
    else:
        strength = "none"
    return {
        "artifact_type": "science_tool_artifact_review",
        "ok_result_count": len(ok_results),
        "plan_matched_ok_result_count": len(plan_matched_ok_results),
        "skipped_result_count": sum(1 for result in all_results if result.get("status") == "skipped"),
        "error_result_count": sum(1 for result in all_results if result.get("status") == "error"),
        "artifact_strength": strength if plan_matched_ok_results else "none",
        "usable_for_science_tool_qa": bool(plan_matched_ok_results) and strength in {"strong", "medium"},
        "plan_mismatch_reason": ""
        if plan_matched_ok_results
        else "No ok tool result matched the gate-selected tool family and reasoning role.",
    }


def _compact_tool_result(result: dict[str, Any]) -> dict[str, Any]:
    payload = result.get("result") if isinstance(result.get("result"), dict) else {}
    compact_payload: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, list):
            compact_payload[key] = value[:5]
        elif isinstance(value, dict):
            compact_payload[key] = dict(list(value.items())[:8])
        else:
            compact_payload[key] = value
        if len(compact_payload) >= 8:
            break
    target = result.get("target") if isinstance(result.get("target"), dict) else {}
    return {
        "tool_family": str(result.get("tool_family") or ""),
        "operation": str(result.get("operation") or ""),
        "status": str(result.get("status") or ""),
        "target_type": str(target.get("target_type") or ""),
        "query": str(target.get("query") or ""),
        "result": compact_payload,
        "error": str(result.get("error") or "")[:240],
    }


def _science_tool_execution_summary(
    plan_artifact: dict[str, Any],
    retrieval_artifact: dict[str, Any],
    science_artifact: dict[str, Any],
    artifact_review: dict[str, Any],
) -> dict[str, Any]:
    targets = [
        {
            "target_type": str(target.get("target_type") or ""),
            "query": str(target.get("query") or ""),
            "source_hint": str(target.get("source_hint") or ""),
        }
        for target in plan_artifact.get("retrieval_targets") or []
        if isinstance(target, dict)
    ][:8]
    tool_results = [
        _compact_tool_result(result)
        for candidate in science_artifact.get("candidates") or []
        if isinstance(candidate, dict)
        for result in candidate.get("science_results") or []
        if isinstance(result, dict)
    ][:8]
    return {
        "artifact_type": "science_tool_execution_summary",
        "tool_family": str(plan_artifact.get("tool_family") or ""),
        "tool_reasoning_role": str(plan_artifact.get("tool_reasoning_role") or ""),
        "subgraph_integration": str(plan_artifact.get("subgraph_integration") or ""),
        "tool_dependent_intermediate_conclusion": str(
            plan_artifact.get("tool_dependent_intermediate_conclusion") or ""
        ).strip(),
        "bridge_to_claim": str(plan_artifact.get("bridge_to_claim") or "").strip(),
        "target_count": len(plan_artifact.get("retrieval_targets") or []),
        "retrieval_result_count": sum(len(candidate.get("results") or []) for candidate in retrieval_artifact.get("candidates") or [] if isinstance(candidate, dict)),
        "artifact_strength": str(artifact_review.get("artifact_strength") or ""),
        "usable_for_science_tool_qa": bool(artifact_review.get("usable_for_science_tool_qa")),
        "ok_result_count": int(artifact_review.get("ok_result_count") or 0),
        "plan_matched_ok_result_count": int(artifact_review.get("plan_matched_ok_result_count") or 0),
        "plan_mismatch_reason": str(artifact_review.get("plan_mismatch_reason") or ""),
        "targets": targets,
        "tool_results": tool_results,
        "answer_requirement": (
            "Use these frozen tool outputs to establish the tool-dependent intermediate conclusion, "
            "then use bridge_to_claim to connect that conclusion back to the focal claim with the selected references."
        ),
    }


def _attach_science_tool_artifacts(
    candidate: dict[str, Any],
    *,
    enable_web: bool,
    max_targets: int,
    timeout: float,
) -> None:
    targets = _science_targets_for_candidate(candidate, max_targets=max_targets)
    plan_artifact = _build_science_tool_plan_artifact(candidate, targets)
    agent_artifacts = run_science_execution_agent(
        candidate=candidate,
        plan_artifact=plan_artifact,
        targets=targets,
        enable_web=enable_web,
        timeout=timeout,
        science_tool_runner=run_science_tools_on_retrieval_artifact,
    )
    retrieval_artifact = agent_artifacts["code_audit_retrieval_artifact"]
    science_artifact = agent_artifacts["science_tool_execution_artifact"]
    artifact_review = _science_tool_artifact_review(science_artifact, plan_artifact=plan_artifact)
    summary = _science_tool_execution_summary(plan_artifact, retrieval_artifact, science_artifact, artifact_review)
    candidate["science_tool_plan_artifact"] = plan_artifact
    candidate["code_audit_retrieval_artifact"] = retrieval_artifact
    candidate["science_tool_execution_artifact"] = science_artifact
    candidate["science_execution_trace_artifact"] = agent_artifacts["science_execution_trace_artifact"]
    candidate["science_tool_artifact_review"] = artifact_review
    contract = candidate.get("code_execution_contract") if isinstance(candidate.get("code_execution_contract"), dict) else {}
    if contract:
        contract["science_tool_audit"] = True
        contract["science_tool_execution_artifact_summary"] = summary


def _code_execution_contract(candidate: dict[str, Any]) -> dict[str, Any]:
    signal = candidate.get("candidate_selection", {}).get("code_audit_signal", {})
    profile = str(signal.get("audit_profile") or "code_operation_audit")
    if profile == "arrhenius_fit_audit":
        expected_operations = [
            "extract or transcribe the reported temperature, rate, and uncertainty values from the selected table/figure or supplied data file",
            "fit ln(k) against 1/T for the full Arrhenius window",
            "repeat the fit over narrower justified temperature windows",
            "propagate rate-constant uncertainty by weighted least squares or Monte Carlo resampling when uncertainties are available",
            "inspect the intercept-derived prefactor A or ln(A) together with Ea to detect compensation/covariance",
        ]
        guardrail = (
            "Do not treat an Ea decrease as an independent stable signal unless the slope trend survives "
            "reasonable window choices and rate-error propagation, and the intercept/prefactor behavior is not carrying the apparent effect."
        )
    elif profile == "regression_or_qsar_audit":
        expected_operations = [
            "extract or transcribe the reported regression/QSAR points, coefficients, errors, or grouped summary values from the selected materials",
            "recompute the fitted relationship or reported metric where the visible data allow it",
            "test sensitivity to alternative fitting choices, such as fixed versus free slope, excluded points, grouping choices, or transformed variables",
            "propagate reported uncertainty or use resampling/leave-one-out checks when point-level data are available",
            "compare fitted parameters and residual/error behavior before accepting the reported quantitative interpretation",
        ]
        guardrail = (
            "Do not treat the reported regression/QSAR interpretation as stable unless it survives reasonable fit-choice "
            "or data-subset checks and the residual/error pattern does not suggest a fragile conclusion."
        )
    elif profile == "predictive_performance_audit":
        expected_operations = [
            "extract or transcribe the reported model metrics, baselines, folds, classes, or external-validation values from the selected materials",
            "recompute ranking and effect-size gaps between the focal method and baselines where table values allow it",
            "check whether the conclusion depends on one metric, one class, one split, or one external-validation subset",
            "inspect error, variability, misclassification, or confidence information when reported",
            "summarize whether the reported model-performance advantage remains stable under these metric and subset checks",
        ]
        guardrail = (
            "Do not treat a model-performance claim as robust merely because one headline metric is best; "
            "check rankings, metric consistency, subset/class behavior, and reported error or variability."
        )
    elif profile in {
        "molecular_identifier_audit",
        "sequence_identifier_audit",
        "material_spectrum_retrieval_audit",
        "external_retrieval_audit",
    }:
        expected_operations = [
            "use search only to retrieve the specific identifiers or standard machine-readable materials named in the selected references",
            "record accepted sources and disambiguating identifiers before running code on retrieved materials",
            "parse the retrieved identifiers, sequences, spectra, structures, or metadata with appropriate scientific Python tools where available",
            "combine the retrieved/code-derived check with all selected figure/table evidence to evaluate the focal claim",
            "do not treat external retrieval alone as sufficient if the selected figures/tables do not support the claim",
        ]
        guardrail = (
            "Search is a supporting step for the focal claim, not a replacement for the selected figures/tables; "
            "external materials must be source-checked and tied back to the claim evidence."
        )
    elif profile in {"physics_parameter_audit", "spectrum_or_peak_audit"}:
        expected_operations = [
            "extract or transcribe the relevant physical parameters, peak positions, deviations, uncertainties, or counts from all selected figures/tables",
            "use scientific Python tools to parse units, compare parameter ranges, summarize deviations, or propagate uncertainty where applicable",
            "check whether the computed summaries support the focal physical interpretation across the selected evidence",
            "state limitations when the figure/table material supports only part of the focal claim",
        ]
        guardrail = (
            "Do not treat a physical interpretation as code-checked unless the selected figures/tables and computed summaries jointly support it."
        )
    else:
        expected_operations = [
            "extract, transcribe, digitize, or parse the relevant structured data from the selected figures/tables",
            "use code to count, group, sort, rank, filter, compare, plot, or recompute the operation implied by the question",
            "check whether the result changes under reasonable parsing, grouping, subset, or transformation choices",
            "inspect any reported uncertainty, error, labels, categories, or validation evidence when available",
            "state whether the code-level result supports the reported interpretation or exposes a limitation",
        ]
        guardrail = (
            "Do not treat the reported interpretation as code-verified unless the requested extraction or computation supports it."
        )
    llm_gate = signal.get("code_audit_llm_gate") if isinstance(signal.get("code_audit_llm_gate"), dict) else {}
    science_tool_gate = signal.get("science_tool_gate_review") if isinstance(signal.get("science_tool_gate_review"), dict) else {}
    llm_expected_operations = _dedupe_strings(signal.get("llm_expected_operations") or [], max_items=8)
    if llm_expected_operations:
        expected_operations = _dedupe_strings([*llm_expected_operations, *expected_operations], max_items=10)
    contract = {
        "mode": _QA_MODE_CODE_AUDIT,
        "audit_profile": profile,
        "must_be_code_solvable": True,
        "must_answer_final_claim": True,
        "code_is_supporting_step": True,
        "focal_claim_id": str(candidate.get("focal_claim_id") or ""),
        "focal_claim_text": _candidate_focal_claim_text(candidate),
        "code_operation_anchors": _code_operation_anchors(candidate),
        "numeric_audit_anchors": _numeric_audit_anchors(candidate),
        "expected_operations": expected_operations,
        "answer_guardrail": guardrail,
        "selected_reference_ids": [str(item) for item in candidate.get("selected_reference_ids") or []],
    }
    if llm_gate:
        contract["llm_gate_review"] = deepcopy(llm_gate)
        contract["suggested_tool_families"] = _dedupe_strings(signal.get("suggested_tool_families") or [], max_items=8)
        contract["required_tool_inputs"] = _dedupe_strings(signal.get("required_tool_inputs") or [], max_items=8)
    if science_tool_gate:
        contract["science_tool_audit"] = True
        contract["science_tool_gate_review"] = deepcopy(science_tool_gate)
        contract["suggested_tool_families"] = _dedupe_strings(signal.get("suggested_tool_families") or [], max_items=8)
        contract["required_tool_inputs"] = _dedupe_strings(signal.get("required_tool_inputs") or [], max_items=8)
        contract["expected_tool_outputs"] = _dedupe_strings(signal.get("expected_tool_outputs") or [], max_items=8)
    return contract


def _candidate_focal_claim_text(candidate: dict[str, Any]) -> str:
    focal_claim_id = str(candidate.get("focal_claim_id") or "").strip()
    subgraph = candidate.get("subgraph") if isinstance(candidate.get("subgraph"), dict) else {}
    for node in subgraph.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        if str(node.get("id") or "") != focal_claim_id:
            continue
        return str(node.get("label") or node.get("derived_statement") or "").strip()
    return ""


def _code_operation_anchors(candidate: dict[str, Any], *, max_items: int = 5) -> list[str]:
    subgraph = candidate.get("subgraph") if isinstance(candidate.get("subgraph"), dict) else {}
    nodes = subgraph.get("nodes") if isinstance(subgraph.get("nodes"), list) else []
    keywords = (
        _CODE_AUDIT_METRIC_KEYWORDS
        + _CODE_AUDIT_DATA_KEYWORDS
        + _CODE_AUDIT_METHOD_KEYWORDS
        + _CODE_AUDIT_OPERATION_KEYWORDS
    )
    anchors: list[str] = []
    seen: set[str] = set()
    for node in nodes:
        if not isinstance(node, dict):
            continue
        text = str(node.get("label") or node.get("derived_statement") or "").strip()
        if not text:
            continue
        lowered = text.lower()
        if not any(keyword in lowered for keyword in keywords):
            continue
        compact = re.sub(r"\s+", " ", text)
        if len(compact) > 360:
            compact = compact[:357].rstrip() + "..."
        key = compact.lower()
        if key in seen:
            continue
        anchors.append(compact)
        seen.add(key)
        if len(anchors) >= max_items:
            break
    return anchors


def _numeric_audit_anchors(candidate: dict[str, Any], *, max_items: int = 5) -> list[str]:
    subgraph = candidate.get("subgraph") if isinstance(candidate.get("subgraph"), dict) else {}
    nodes = subgraph.get("nodes") if isinstance(subgraph.get("nodes"), list) else []
    keywords = (
        "slope",
        "intercept",
        "regression",
        "fit",
        "error",
        "uncertainty",
        "confidence",
        "p <",
        "p =",
        "auc",
        "accuracy",
        "f1",
        "mae",
        "mape",
        "rmse",
        "fold",
        "lower",
        "higher",
        "versus",
        "±",
        "%",
    )
    anchors: list[str] = []
    seen: set[str] = set()
    for node in nodes:
        if not isinstance(node, dict):
            continue
        text = str(node.get("label") or node.get("derived_statement") or "").strip()
        if not text or not re.search(r"\d", text):
            continue
        lowered = text.lower()
        if not any(keyword in lowered for keyword in keywords):
            continue
        compact = re.sub(r"\s+", " ", text)
        if len(compact) > 360:
            compact = compact[:357].rstrip() + "..."
        key = compact.lower()
        if key in seen:
            continue
        anchors.append(compact)
        seen.add(key)
        if len(anchors) >= max_items:
            break
    return anchors


def _apply_qa_mode_payload(candidate: dict[str, Any], *, qa_mode: str) -> None:
    if qa_mode == _QA_MODE_CODE_AUDIT:
        candidate["qa_mode"] = qa_mode
        candidate["code_execution_contract"] = _code_execution_contract(candidate)


def _candidate_has_code_audit_signal(candidate: dict[str, Any]) -> bool:
    signal = (candidate.get("candidate_selection") or {}).get("code_audit_signal")
    return isinstance(signal, dict) and bool(signal.get("is_code_audit_candidate"))


def _candidate_qa_mode(global_qa_mode: str, candidate: dict[str, Any]) -> str:
    if global_qa_mode == _QA_MODE_CODE_AUDIT:
        return _QA_MODE_CODE_AUDIT
    if global_qa_mode == _QA_MODE_MIXED_CODE_AUDIT and _candidate_has_code_audit_signal(candidate):
        return _QA_MODE_CODE_AUDIT
    return _QA_MODE_DEFAULT


def _rubric_score(rubric: dict[str, Any]) -> float:
    return float(rubric.get("overall_score") or 0.0)


def _dimension_scores(rubric: dict[str, Any]) -> dict[str, float]:
    dimensions = rubric.get("dimensions")
    if not isinstance(dimensions, dict):
        return {}
    return {
        str(key): float(item.get("normalized_score") or 0.0)
        for key, item in dimensions.items()
        if isinstance(item, dict)
    }

def _rubric_nonworse(candidate: dict[str, Any], baseline: dict[str, Any]) -> bool:
    candidate_scores = _dimension_scores(candidate)
    baseline_scores = _dimension_scores(baseline)
    if not candidate_scores or not baseline_scores:
        return False
    for key, score in baseline_scores.items():
        if candidate_scores.get(key, -1) < score:
            return False
    return True


def _hard_check_issues(findings: list[dict[str, Any]]) -> list[dict[str, str]]:
    severity_rank = {"high": 0, "medium": 1, "low": 2}
    rows: list[dict[str, str]] = []
    for finding in sorted(
        findings,
        key=lambda item: (severity_rank.get(str(item.get("severity") or "").lower(), 9), str(item.get("check_id") or "")),
    ):
        if not isinstance(finding, dict):
            continue
        rows.append(
            {
                "dimension": "stem_naturalness"
                if str(finding.get("check_id") or "") != "answer_leakage"
                else "non_leakage",
                "severity": str(finding.get("severity") or "high") if str(finding.get("severity") or "") in {"low", "medium", "high"} else "high",
                "reason": str(finding.get("reason") or "Hard check failed."),
                "fix": str(finding.get("rewrite_advice") or "Rewrite the question to avoid this hard-check failure."),
            }
        )
        if len(rows) >= 5:
            break
    return rows


def _hard_check_only_rubric(hard_checks: dict[str, Any]) -> dict[str, Any]:
    dimensions = {
        dim_id: {
            "raw_score": 0 if dim_id in {"stem_naturalness", "non_leakage", "answer_shaping"} else 1,
            "max_score": 1,
            "normalized_score": 0.0 if dim_id in {"stem_naturalness", "non_leakage", "answer_shaping"} else 1.0,
            "weight": QUESTION_RUBRIC_DIMENSION_WEIGHTS[dim_id],
        }
        for dim_id in QUESTION_RUBRIC_DIMENSIONS
    }
    weighted_sum = sum(float(item["normalized_score"]) * float(item["weight"]) for item in dimensions.values())
    total_weight = sum(float(item["weight"]) for item in dimensions.values())
    return {
        "dimensions": dimensions,
        "overall_score": round((weighted_sum / total_weight) * 100.0, 3) if total_weight else 0,
        "rewrite_recommended": True,
        "summary": "High-risk hard checks failed before semantic rubric scoring.",
        "issues": _hard_check_issues(hard_checks.get("findings") or []),
        "hard_check_findings": hard_checks["findings"],
        "hard_check_failed_ids": hard_checks["failed_check_ids"],
        "hard_check_has_high_risk": hard_checks["has_high_risk"],
        "rubric_skipped_by_hard_check": True,
    }


def _science_tool_forbidden_question_names(contract: dict[str, Any] | None) -> list[str]:
    if not isinstance(contract, dict):
        return []
    summary = contract.get("science_tool_execution_artifact_summary")
    if not isinstance(summary, dict) or not summary:
        return []
    return list(_SCIENCE_TOOL_STEM_FORBIDDEN_NAMES)


def _evaluate_question_rubric_after_hard_checks(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    ids: list[str],
    planner_payload: dict[str, Any],
    question_payload: dict[str, Any],
    *,
    discipline: str,
    model: str | None,
    forbidden_provider_names: list[str] | None = None,
) -> dict[str, Any]:
    hard_checks = evaluate_question_hard_checks(
        _question_text(question_payload),
        discipline=discipline,
        forbidden_provider_names=forbidden_provider_names,
    )
    if bool(hard_checks.get("has_high_risk")):
        return _hard_check_only_rubric(hard_checks)
    rubric = evaluate_question_rubric_with_llm(
        doc,
        gold_derivation,
        ids,
        planner_payload,
        question_payload,
        discipline=discipline,
        model=model,
    )
    enriched = deepcopy(rubric)
    enriched["hard_check_findings"] = hard_checks["findings"]
    enriched["hard_check_failed_ids"] = hard_checks["failed_check_ids"]
    enriched["hard_check_has_high_risk"] = hard_checks["has_high_risk"]
    enriched["rubric_skipped_by_hard_check"] = False
    return enriched


def _rewrite_should_trigger(rubric: dict[str, Any]) -> bool:
    if bool(rubric.get("rewrite_recommended")):
        return True
    if bool(rubric.get("hard_check_has_high_risk")):
        return True
    if _rubric_score(rubric) < QUESTION_RUBRIC_PASSING_SCORE:
        return True
    scores = _dimension_scores(rubric)
    if any(scores.get(name, 1.0) < 0.5 for name in QUESTION_RUBRIC_CRITICAL_DIMENSIONS):
        return True
    return False


def _rewrite_target_reached(rubric: dict[str, Any]) -> bool:
    return _rubric_score(rubric) >= QUESTION_RUBRIC_PASSING_SCORE and not bool(rubric.get("hard_check_has_high_risk"))


def _reference_label(node: dict[str, Any]) -> str:
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    for raw in (attrs.get("citation"), node.get("citation_hint"), node.get("caption_text"), node.get("label")):
        text = str(raw or "").strip()
        if text:
            ext_table_match = re.search(r"\bExtended\s+Data\s+Table\s*\d+[A-Za-z]?\b", text, flags=re.IGNORECASE)
            if ext_table_match:
                label = ext_table_match.group(0).strip()
                return re.sub(r"\s+", " ", label)
            match = re.search(r"\b(?:Figure|Fig\.?|Table)\s*\d+[A-Za-z]?\b", text, flags=re.IGNORECASE)
            if match:
                label = match.group(0).strip()
                if label.lower().startswith("fig"):
                    number = re.search(r"\d+[A-Za-z]?", label)
                    return f"Figure {number.group(0)}" if number else label
                return label[0].upper() + label[1:]
    return ""


def _qa_reference_relabel_spec(doc: dict[str, Any], ids: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    nodes = {
        str(node.get("id") or "").strip(): node
        for node in doc.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "").strip()
    }
    id_map: dict[str, str] = {}
    label_map: dict[str, str] = {}
    figure_index = 0
    table_index = 0
    for old_id in ids:
        node = nodes.get(str(old_id))
        if not isinstance(node, dict):
            continue
        ref_type = str(node.get("type") or "").strip().lower()
        if ref_type == "figure_ref":
            figure_index += 1
            new_id = f"image_{figure_index}"
            new_label = f"Figure {figure_index}"
        elif ref_type == "table_ref":
            table_index += 1
            new_id = f"table_{table_index}"
            new_label = f"Table {table_index}"
        else:
            continue
        id_map[str(old_id)] = new_id
        old_label = _reference_label(node)
        if old_label:
            label_map[old_label] = new_label
    return id_map, label_map


def _replace_reference_labels(text: str, label_map: dict[str, str]) -> str:
    out = str(text or "")
    for old_label, new_label in sorted(label_map.items(), key=lambda item: len(item[0]), reverse=True):
        if old_label and new_label and old_label != new_label:
            out = out.replace(old_label, new_label)
    return out


def _relabel_reference_value(value: Any, id_map: dict[str, str], label_map: dict[str, str]) -> Any:
    if isinstance(value, str):
        if value in id_map:
            return id_map[value]
        return _replace_reference_labels(value, label_map)
    if isinstance(value, list):
        return [_relabel_reference_value(item, id_map, label_map) for item in value]
    if isinstance(value, dict):
        return {
            key: _relabel_reference_value(item, id_map, label_map)
            for key, item in value.items()
        }
    return value


def _normalize_qa_reference_nodes(candidate: dict[str, Any], id_map: dict[str, str]) -> None:
    ref_labels: dict[str, str] = {}
    for old_id, new_id in id_map.items():
        if new_id.startswith("image_"):
            ref_labels[new_id] = f"Figure {int(new_id.split('_', 1)[1])}"
        elif new_id.startswith("table_"):
            ref_labels[new_id] = f"Table {int(new_id.split('_', 1)[1])}"
    subgraph = candidate.get("subgraph") if isinstance(candidate.get("subgraph"), dict) else {}
    for node in subgraph.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        node_id = str(node.get("id") or "").strip()
        label = ref_labels.get(node_id)
        if not label:
            continue
        attrs = node.get("attributes")
        if not isinstance(attrs, dict):
            attrs = {}
            node["attributes"] = attrs
        attrs["citation"] = label
        node["citation_hint"] = label
        if not str(node.get("caption_text") or "").strip():
            node["caption_text"] = label


def _relabel_candidate_references(candidate: dict[str, Any], doc: dict[str, Any], ids: list[str]) -> dict[str, Any]:
    id_map, label_map = _qa_reference_relabel_spec(doc, ids)
    relabeled = _relabel_reference_value(candidate, id_map, label_map)
    if not isinstance(relabeled, dict):
        raise ValueError("QA candidate relabel produced a non-object payload")
    _normalize_qa_reference_nodes(relabeled, id_map)
    _assert_no_reference_leaks(relabeled, list(id_map))
    return relabeled


def _candidate_doc_for_llm(source_doc: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    subgraph = candidate.get("subgraph") if isinstance(candidate.get("subgraph"), dict) else {}
    doc = deepcopy(source_doc)
    doc["nodes"] = deepcopy(subgraph.get("nodes") or [])
    doc["edges"] = deepcopy(subgraph.get("edges") or [])
    doc["article_summary"] = subgraph.get("article_summary", doc.get("article_summary"))
    return doc


def _assert_no_legacy_ref_ids(value: Any, path: str = "$") -> None:
    if isinstance(value, str):
        match = _LEGACY_REF_ID_RE.search(value)
        if match:
            raise ValueError(f"legacy graph reference id leaked into QA payload at {path}: {match.group(0)}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_no_legacy_ref_ids(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_no_legacy_ref_ids(item, f"{path}.{key}")


def _assert_no_old_reference_id_values(value: Any, old_ids: list[str], path: str = "$") -> None:
    old_id_set = {str(item).strip() for item in old_ids if str(item).strip()}
    if not old_id_set:
        return
    if isinstance(value, str):
        if value in old_id_set:
            raise ValueError(f"old graph reference id leaked into QA payload at {path}: {value}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_no_old_reference_id_values(item, old_ids, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_no_old_reference_id_values(item, old_ids, f"{path}.{key}")


def _assert_no_reference_leaks(value: Any, old_ids: list[str] | None = None) -> None:
    _assert_no_legacy_ref_ids(value)
    _assert_no_old_reference_id_values(value, old_ids or [])


def _build_candidate_output(
    *,
    source_graph: str,
    doc: dict[str, Any],
    resolved_discipline: str,
    prompt_profile: str,
    ids: list[str],
    proven: set[str],
    focal: str | None,
    witness: set[str],
    candidate_id: str,
    candidate_meta: dict[str, Any],
    eff_rlo: int,
    eff_rhi: int,
) -> dict[str, Any]:
    if focal and witness:
        subgraph = subgraph_from_node_set(
            doc,
            witness,
            ids,
            derivation_mode="focal_claim_witness",
            focal_claim_id=focal,
            full_proven_size=len(proven),
        )
        gold_derivation = build_gold_derivation(
            doc,
            ids,
            proven,
            witness=witness,
            focal_claim_id=focal,
        )
        logger.info(
            "QA 候选 %s 采用焦点论点 %s 的向后见证（%d 节点，全图合取可激活 %d 节点）",
            candidate_id,
            focal,
            len(witness),
            len(proven),
        )
    else:
        subgraph = subgraph_from_proven(doc, proven, ids)
        gold_derivation = build_gold_derivation(doc, ids, proven)

    ref_n = sum(
        1
        for node in subgraph.get("nodes") or []
        if isinstance(node, dict)
        and str(node.get("type", "") or "").lower() in {"figure_ref", "table_ref"}
    )
    subgraph_meta = subgraph.setdefault("subgraph_meta", {})
    subgraph_meta["ref_count_min"] = eff_rlo
    subgraph_meta["ref_count_max"] = eff_rhi
    subgraph_meta["ref_count_in_subgraph"] = ref_n
    subgraph_meta["ref_constraint_satisfied"] = bool(eff_rlo <= ref_n <= eff_rhi)
    subgraph_meta["candidate_id"] = candidate_id
    if candidate_meta:
        subgraph_meta["candidate_selection"] = deepcopy(candidate_meta)

    candidate = {
        "source_graph": source_graph,
        "article_id": doc.get("article_id"),
        "discipline": resolved_discipline,
        "prompt_profile": prompt_profile,
        "candidate_id": candidate_id,
        "focal_claim_id": focal or "",
        "selected_reference_ids": ids,
        "candidate_selection": deepcopy(candidate_meta),
        "subgraph": subgraph,
        "gold_derivation": gold_derivation,
    }
    return _relabel_candidate_references(candidate, doc, ids)


def _run_llm_for_candidate(
    out: dict[str, Any],
    doc: dict[str, Any],
    *,
    ids: list[str],
    resolved_discipline: str,
    model: str | None = None,
    micro_question_samples: int = 3,
    skip_standard_answer: bool = False,
    evidence_dialogue_cache: dict[tuple[Any, ...], dict[str, Any]] | None = None,
    transition_bridge_cache: dict[tuple[Any, ...], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    gold_derivation = out.get("gold_derivation") or {}
    eligible = gold_derivation.get("qa_eligible_claim_ids") or []
    if not eligible:
        logger.warning(
            "合取推导下无可命题论点（qa_eligible_claim_ids 为空），跳过 LLM；请扩大图/表集合或检查入边。"
        )
        out["llm_qa_skipped"] = "no_conjunction_claims"
        return out

    if not gold_derivation.get("preferred_claim_trajectory"):
        logger.warning("当前 gold_derivation 无 preferred_claim_trajectory，跳过三阶段 LLM 生成。")
        out["llm_qa_skipped"] = "no_preferred_claim_trajectory"
        return out

    forbidden_provider_names = _science_tool_forbidden_question_names(out.get("code_execution_contract"))

    try:
        planner_payload = generate_question_planner_with_llm(
            doc,
            gold_derivation,
            ids,
            discipline=resolved_discipline,
            model=model,
            micro_question_samples=micro_question_samples,
            evidence_dialogue_cache=evidence_dialogue_cache,
            transition_bridge_cache=transition_bridge_cache,
        )
        question_payload = generate_question_with_llm(
            doc,
            gold_derivation,
            ids,
            planner_payload,
            discipline=resolved_discipline,
            model=model,
        )
        initial_question_payload = dict(question_payload)
        initial_question_rubric = _evaluate_question_rubric_after_hard_checks(
            doc,
            gold_derivation,
            ids,
            planner_payload,
            question_payload,
            discipline=resolved_discipline,
            model=model,
            forbidden_provider_names=forbidden_provider_names,
        )
        best_question_payload = deepcopy(question_payload)
        best_question_rubric = deepcopy(initial_question_rubric)
        final_question_payload = question_payload
        final_question_rubric = initial_question_rubric
        rewrite_triggered = _rewrite_should_trigger(initial_question_rubric)
        rewrite_trace: dict[str, Any] = {
            "rewrite_triggered": rewrite_triggered,
            "rewrite_attempted": False,
            "rewrite_accepted": False,
            "rewrite_attempt_count": 0,
            "rewrite_stop_reason": "initial_target_reached",
            "rewrite_trigger_reasons": {
                "llm_rewrite_recommended": bool(initial_question_rubric.get("rewrite_recommended")),
                "hard_check_has_high_risk": bool(initial_question_rubric.get("hard_check_has_high_risk")),
                "overall_score_below_threshold": _rubric_score(initial_question_rubric) < QUESTION_RUBRIC_PASSING_SCORE,
                "critical_dimension_low": any(
                    _dimension_scores(initial_question_rubric).get(name, 1.0) < 0.5
                    for name in QUESTION_RUBRIC_CRITICAL_DIMENSIONS
                ),
                "rubric_skipped_by_hard_check": bool(initial_question_rubric.get("rubric_skipped_by_hard_check")),
            },
            "original_question_hard_check_findings": deepcopy(initial_question_rubric.get("hard_check_findings") or []),
            "original_question_payload": deepcopy(initial_question_payload),
            "original_question_llm_rubric": deepcopy(initial_question_rubric),
            "final_question_payload": deepcopy(initial_question_payload),
            "final_question_llm_rubric": deepcopy(initial_question_rubric),
            "rewrite_attempts": [],
        }
        if rewrite_triggered:
            rewrite_trace["rewrite_stop_reason"] = "max_rewrite_attempts_reached"
            current_question_payload = deepcopy(best_question_payload)
            current_question_rubric = deepcopy(best_question_rubric)
            stalled_attempts = 0
            for attempt_idx in range(1, _MAX_QUESTION_REWRITE_ATTEMPTS + 1):
                rewritten_question_payload = rewrite_question_with_llm(
                    doc,
                    gold_derivation,
                    ids,
                    planner_payload,
                    current_question_payload,
                    current_question_rubric,
                    deepcopy(rewrite_trace["rewrite_attempts"]),
                    discipline=resolved_discipline,
                    model=model,
                )
                rewritten_question_rubric = _evaluate_question_rubric_after_hard_checks(
                    doc,
                    gold_derivation,
                    ids,
                    planner_payload,
                    rewritten_question_payload,
                    discipline=resolved_discipline,
                    model=model,
                    forbidden_provider_names=forbidden_provider_names,
                )
                rewrite_trace["rewrite_attempted"] = True
                rewrite_trace["rewrite_attempt_count"] = attempt_idx
                rewrite_trace["rewritten_question_payload"] = deepcopy(rewritten_question_payload)
                rewrite_trace["rewritten_question_llm_rubric"] = deepcopy(rewritten_question_rubric)
                question_changed = _question_text(rewritten_question_payload) != _question_text(current_question_payload)
                candidate_score = _rubric_score(rewritten_question_rubric)
                best_score_before = _rubric_score(best_question_rubric)
                accepted = False
                accept_reason = "rewrite_no_change"
                if not question_changed:
                    accept_reason = "rewrite_no_change"
                elif candidate_score > best_score_before:
                    accepted = True
                    accept_reason = "score_improved"
                elif candidate_score == best_score_before and _rubric_nonworse(
                    rewritten_question_rubric,
                    best_question_rubric,
                ):
                    accepted = True
                    accept_reason = "score_tied_nonworse"
                else:
                    accept_reason = "score_regressed"
                rewrite_trace["rewrite_attempts"].append(
                    {
                        "attempt": attempt_idx,
                        "input_question_payload": deepcopy(current_question_payload),
                        "input_question_llm_rubric": deepcopy(current_question_rubric),
                        "candidate_question_payload": deepcopy(rewritten_question_payload),
                        "candidate_question_llm_rubric": deepcopy(rewritten_question_rubric),
                        "candidate_hard_check_findings": deepcopy(rewritten_question_rubric.get("hard_check_findings") or []),
                        "candidate_score": candidate_score,
                        "best_score_before": best_score_before,
                        "best_score_after": max(best_score_before, candidate_score) if accepted else best_score_before,
                        "accepted": accepted,
                        "accept_reason": accept_reason,
                        "question_changed": question_changed,
                    }
                )
                if accepted:
                    stalled_attempts = 0
                    best_question_payload = deepcopy(rewritten_question_payload)
                    best_question_rubric = deepcopy(rewritten_question_rubric)
                    current_question_payload = deepcopy(best_question_payload)
                    current_question_rubric = deepcopy(best_question_rubric)
                    rewrite_trace["rewrite_accepted"] = True
                else:
                    stalled_attempts += 1
                    current_question_payload = deepcopy(best_question_payload)
                    current_question_rubric = deepcopy(best_question_rubric)
                if _rewrite_target_reached(best_question_rubric):
                    rewrite_trace["rewrite_stop_reason"] = "target_reached"
                    break
                if stalled_attempts >= 2:
                    rewrite_trace["rewrite_stop_reason"] = "stalled"
                    break
            final_question_payload = deepcopy(best_question_payload)
            final_question_rubric = deepcopy(best_question_rubric)
        rewrite_trace["final_question_payload"] = deepcopy(final_question_payload)
        rewrite_trace["final_question_llm_rubric"] = deepcopy(final_question_rubric)
        out["llm_question_planner"] = planner_payload
        out["llm_question"] = final_question_payload
        if skip_standard_answer:
            out["llm_standard_answer_skipped"] = "skip_standard_answer"
        else:
            standard_payload = generate_standard_answer_with_llm(
                doc,
                gold_derivation,
                ids,
                final_question_payload,
                discipline=resolved_discipline,
                model=model,
            )
            out["llm_standard_answer"] = standard_payload
        out["question_llm_rubric"] = final_question_rubric
        out["question_rewrite_trace"] = rewrite_trace
    except Exception as exc:
        logger.exception("multihop qa three-stage generation failed")
        out["llm_qa_error"] = str(exc)
    return out


def _run_pipeline_impl(
    graph_path: Path | str,
    *,
    discipline: str,
    figure_ids: list[str] | None,
    n_figures: tuple[int, int] = (2, 4),
    skip_llm: bool = False,
    skip_standard_answer: bool = False,
    model: str | None = None,
    ref_count_min: int | None = None,
    ref_count_max: int | None = None,
    micro_question_samples: int = 3,
    qa_mode: str = _QA_MODE_DEFAULT,
    code_audit_llm_gate: bool = False,
    code_audit_llm_max_candidates: int = _DEFAULT_CODE_AUDIT_LLM_GATE_MAX_CANDIDATES,
    science_tool_gate: bool = False,
    science_tool_max_candidates: int = _DEFAULT_SCIENCE_TOOL_GATE_MAX_CANDIDATES,
    science_tool_enable_web: bool = False,
    science_tool_max_targets: int = 12,
    science_tool_timeout: float = 30.0,
) -> dict[str, Any]:
    graph_path_resolved = Path(graph_path).resolve()
    doc = load_argument_graph(graph_path)
    doc["_graph_base_dir"] = str(graph_path_resolved.parent)
    resolved_qa_mode = _normalize_qa_mode(qa_mode)
    resolved_discipline = resolve_discipline(discipline)
    prompt_profile = resolve_prompt_profile(resolved_discipline)
    graph_discipline = str(doc.get("discipline") or "").strip()
    if graph_discipline and graph_discipline != resolved_discipline:
        raise ValueError(
            f"qa-build discipline {resolved_discipline!r} does not match graph discipline {graph_discipline!r}"
        )
    doc["discipline"] = resolved_discipline
    doc["prompt_profile"] = prompt_profile
    n_min, n_max = n_figures
    eff_rlo = int(ref_count_min) if ref_count_min is not None else int(n_min)
    eff_rhi = int(ref_count_max) if ref_count_max is not None else int(n_max)
    eff_rlo = max(1, min(eff_rlo, eff_rhi))
    eff_rhi = max(eff_rlo, eff_rhi)
    if resolved_qa_mode in {_QA_MODE_CODE_AUDIT, _QA_MODE_MIXED_CODE_AUDIT}:
        eff_rlo = max(2, min(eff_rlo, eff_rhi))
        eff_rhi = max(eff_rlo, eff_rhi)

    code_gate_requested = bool(code_audit_llm_gate) and resolved_qa_mode == _QA_MODE_MIXED_CODE_AUDIT
    science_gate_requested = bool(science_tool_gate) and resolved_qa_mode == _QA_MODE_MIXED_CODE_AUDIT
    if code_gate_requested and science_gate_requested:
        raise ValueError("--code-audit-llm-gate and --science-tool-gate are separate experiments; enable only one")
    gate_requested = code_gate_requested or science_gate_requested
    gate_active = bool(gate_requested and not skip_llm)
    code_gate_active = bool(code_gate_requested and not skip_llm)
    science_gate_active = bool(science_gate_requested and not skip_llm)
    gated_meta_by_key: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    gate_trace: list[dict[str, Any]] = []
    gate_run_meta: dict[str, Any] = {}
    gate_token_calls: list[dict[str, Any]] = []
    candidate_specs: list[dict[str, Any]] = []
    if figure_ids:
        ids = list(figure_ids)
        eff_min = n_min
        if len(ids) < eff_min:
            if len(ids) >= 2:
                eff_min = len(ids)
            elif not ids:
                raise ValueError(f"图中无 figure_ref/table_ref 节点，无法构造多跳图文 QA: {graph_path}")
            else:
                raise ValueError(f"需要至少 {n_min} 个图/表节点，当前为 {len(ids)}: {ids}")
        if not (eff_min <= len(ids) <= n_max):
            raise ValueError(f"需要 {eff_min}-{n_max} 个图/表节点，当前为 {len(ids)}: {ids}")
        if not (eff_rlo <= len(ids) <= eff_rhi):
            raise ValueError(
                f"手动指定的图/表引用数为 {len(ids)}，不在允许范围 [{eff_rlo}, {eff_rhi}] "
                f"（由 ref_count_min/max 或 n_figures 推导）"
            )
        proven = compute_proven_conjunction(ids, doc)
        code_audit_signal: dict[str, Any] = {}
        if resolved_qa_mode == _QA_MODE_CODE_AUDIT:
            focal, witness, code_audit_signal = _best_code_audit_focal_claim_and_witness(doc, proven)
        else:
            focal, witness = best_focal_claim_and_witness(doc, proven)
            if resolved_qa_mode == _QA_MODE_MIXED_CODE_AUDIT and witness:
                strict_signal = _code_audit_candidate_signal(doc, witness)
                if science_gate_active:
                    science_signal = _science_tool_candidate_signal(
                        doc,
                        witness,
                        claim_id=str(focal or ""),
                        max_targets=max(1, int(science_tool_max_targets)),
                        reference_ids=ids,
                    )
                    strict_signal = _code_audit_candidate_signal(doc, witness)
                    if bool(science_signal.get("is_science_tool_candidate")):
                        with collect_llm_token_usage() as calls:
                            review = _review_science_tool_candidate_with_llm(
                                doc,
                                SimpleNamespace(
                                    claim_id=focal or "",
                                    witness_node_ids=frozenset(witness),
                                    reference_ids=tuple(ids),
                                    reference_count=len(ids),
                                    dependency_depth=0,
                                    node_count=len(witness),
                                ),
                                science_signal,
                                model=model,
                            )
                        gate_token_calls.extend(calls)
                    else:
                        review = _normalize_science_tool_gate_review(
                            {
                                "keep_for_science_tool_qa": False,
                                "science_tool_necessity": "incidental",
                                "claim_relevance": "weak",
                                "tool_input_status": "missing",
                                "expected_artifact_strength": "weak",
                                "leakage_risk": "high",
                                "tool_family": "mixed_science",
                                "required_inputs": [],
                                "expected_operations": [],
                                "expected_tool_outputs": [],
                                "why_science_tool_needed": "",
                                "risk_flags": ["no_science_tool_input"],
                                "reason": "Manual candidate did not expose a concrete science-tool input.",
                            }
                        )
                    normalized_status = str(review.get("review_status") or "").strip().lower()
                    if normalized_status not in {"completed", "error"}:
                        normalized_status = "error" if review.get("error") else "completed"
                    code_audit_signal = _code_audit_signal_with_science_tool_gate(strict_signal, science_signal, review)
                    gate_trace.append(
                        {
                            "claim_id": str(focal or ""),
                            "candidate_source": "manual_references",
                            "reference_count": len(ids),
                            "references": _reference_trace_entries(doc, ids),
                            "science_tool_target_count": int(science_signal.get("target_count") or 0),
                            "science_tool_target_types": deepcopy(science_signal.get("target_types") or []),
                            "signal_tier": str(science_signal.get("signal_tier") or ""),
                            "executable_strong_count": int(science_signal.get("executable_strong_count") or 0),
                            "schema_only_count": int(science_signal.get("schema_only_count") or 0),
                            "target_provenance_summary": deepcopy(science_signal.get("target_provenance") or []),
                            "target_supporting_excerpt": str(science_signal.get("target_supporting_excerpt") or ""),
                            "tool_family": str(review.get("tool_family") or science_signal.get("tool_family") or ""),
                            "review_status": normalized_status,
                            "tool_reasoning_role": str(review.get("tool_reasoning_role") or ""),
                            "subgraph_integration": str(review.get("subgraph_integration") or ""),
                            "tool_dependent_intermediate_conclusion": str(
                                review.get("tool_dependent_intermediate_conclusion") or ""
                            ).strip(),
                            "gate_passed": bool(code_audit_signal.get("science_tool_gate_passed")),
                            "selected_for_science_tool_qa": bool(code_audit_signal.get("is_code_audit_candidate")),
                            "selected_for_code_qa": bool(code_audit_signal.get("is_code_audit_candidate")),
                            "review": deepcopy(review),
                        }
                    )
                    gate_run_meta = {
                        "candidate_source": "manual_references",
                        "main_sampled_candidate_count": 1,
                        "rule_recall_limit": 1,
                        "rule_recalled_candidate_count": 1 if bool(science_signal.get("is_science_tool_candidate")) else 0,
                        "strong_executable_candidate_count": 1 if bool(science_signal.get("is_science_tool_candidate")) else 0,
                        "schema_only_filtered_candidate_count": 1
                        if (not bool(science_signal.get("is_science_tool_candidate")) and int(science_signal.get("schema_only_count") or 0) > 0)
                        else 0,
                        "augmented_candidate_review_count": 0,
                        "final_code_qa_limit": 1,
                        "selected_code_qa_candidate_count": 1 if bool(code_audit_signal.get("is_code_audit_candidate")) else 0,
                        "selected_science_tool_qa_candidate_count": 1 if bool(code_audit_signal.get("is_code_audit_candidate")) else 0,
                        "ordinary_fallback_enabled": False,
                    }
                elif code_gate_active:
                    broad_signal = _code_audit_broad_candidate_signal(doc, witness, strict_signal=strict_signal)
                    manual_candidate = SimpleNamespace(
                        claim_id=focal or "",
                        witness_node_ids=frozenset(witness),
                        reference_ids=tuple(ids),
                        reference_count=len(ids),
                        dependency_depth=0,
                        node_count=len(witness),
                    )
                    if bool(broad_signal.get("is_broad_code_audit_candidate")):
                        with collect_llm_token_usage() as calls:
                            review = _review_code_audit_candidate_with_llm(
                                doc,
                                manual_candidate,
                                strict_signal,
                                broad_signal,
                                model=model,
                            )
                        gate_token_calls.extend(calls)
                    else:
                        review = _normalize_code_audit_llm_gate_review(
                            {
                                "keep_for_code_qa": False,
                                "code_necessity": "incidental",
                                "claim_relevance": "weak",
                                "visible_only_sufficiency": "insufficient",
                                "leakage_risk": "high",
                                "suggested_tool_families": [],
                                "required_inputs": [],
                                "expected_operations": [],
                                "why_not_visible_only": "",
                                "risk_flags": ["no_broad_code_audit_signal"],
                                "reason": "Manual candidate did not match broad code-aware recall signals.",
                            }
                        )
                    code_audit_signal = _code_audit_signal_with_llm_gate(strict_signal, broad_signal, review)
                    gate_trace.append(
                        {
                            "claim_id": str(focal or ""),
                            "reference_count": len(ids),
                            "references": _reference_trace_entries(doc, ids),
                            "strict_code_audit_candidate": bool(strict_signal.get("is_code_audit_candidate")),
                            "broad_signal_score": int(broad_signal.get("signal_score") or 0),
                            "gate_passed": bool(code_audit_signal.get("llm_gate_passed")),
                            "review": deepcopy(review),
                        }
                    )
                    gate_run_meta = {
                        "candidate_source": "manual_references",
                        "main_sampled_candidate_count": 1,
                        "rule_recall_limit": 1,
                        "rule_recalled_candidate_count": 1 if bool(broad_signal.get("is_broad_code_audit_candidate")) else 0,
                        "final_code_qa_limit": 1,
                        "selected_code_qa_candidate_count": 1 if bool(code_audit_signal.get("is_code_audit_candidate")) else 0,
                        "ordinary_fallback_enabled": False,
                    }
                else:
                    code_audit_signal = strict_signal
        include_candidate = not (
            gate_active
            and resolved_qa_mode == _QA_MODE_MIXED_CODE_AUDIT
            and not bool(code_audit_signal.get("is_code_audit_candidate"))
        )
        if include_candidate:
            candidate_meta = {
                "manual_reference_ids": ids,
                "selection_mode": "manual_references",
            }
            if resolved_qa_mode in {_QA_MODE_CODE_AUDIT, _QA_MODE_MIXED_CODE_AUDIT}:
                candidate_meta["code_audit_signal"] = code_audit_signal
            candidate_specs.append(
                {
                    "candidate_id": "candidate_01",
                    "ids": ids,
                    "proven": proven,
                    "focal": focal,
                    "witness": witness,
                    "meta": candidate_meta,
                }
            )
    else:
        if resolved_qa_mode == _QA_MODE_CODE_AUDIT:
            all_candidates = enumerate_claim_witness_candidates(
                doc,
                ref_count_min=eff_rlo,
                ref_count_max=eff_rhi,
            )
            scored_candidates = [
                (candidate, _code_audit_candidate_signal(doc, set(candidate.witness_node_ids)))
                for candidate in all_candidates
            ]
            selected = [
                candidate
                for candidate, signal in sorted(scored_candidates, key=_code_audit_sort_key, reverse=True)
                if bool(signal["is_code_audit_candidate"])
            ][:_MAX_QA_CANDIDATES]
        elif science_gate_active:
            with collect_llm_token_usage() as calls:
                selected, gated_meta_by_key, gate_trace, gate_run_meta = _select_mixed_candidates_with_science_tool_gate(
                    doc,
                    ref_count_min=eff_rlo,
                    ref_count_max=eff_rhi,
                    max_gate_candidates=max(0, int(science_tool_max_candidates)),
                    max_output_candidates=_MAX_QA_CANDIDATES,
                    model=model,
                )
            gate_token_calls.extend(calls)
        elif code_gate_active:
            with collect_llm_token_usage() as calls:
                selected, gated_meta_by_key, gate_trace, gate_run_meta = _select_mixed_candidates_with_llm_gate(
                    doc,
                    ref_count_min=eff_rlo,
                    ref_count_max=eff_rhi,
                    max_gate_candidates=max(0, int(code_audit_llm_max_candidates)),
                    max_output_candidates=_MAX_QA_CANDIDATES,
                    model=model,
                )
            gate_token_calls.extend(calls)
        else:
            selected = select_diverse_claim_witness_candidates(
                doc,
                ref_count_min=eff_rlo,
                ref_count_max=eff_rhi,
                max_candidates=_MAX_QA_CANDIDATES,
            )
        if not selected and not gate_active:
            raise ValueError(
                f"不存在图/表引用数落在 [{eff_rlo}, {eff_rhi}] 内的 claim witness，无法自动构造多跳 QA: {graph_path}"
            )
        for idx, candidate in enumerate(selected, start=1):
            ids = list(candidate.reference_ids)
            code_audit_signal = _code_audit_candidate_signal(doc, set(candidate.witness_node_ids))
            gate_meta = gated_meta_by_key.get(_candidate_identity(candidate)) if gate_active else None
            if science_gate_active:
                if isinstance(gate_meta, dict):
                    code_audit_signal = deepcopy(gate_meta.get("code_audit_signal") or {})
                else:
                    science_signal = _science_tool_candidate_signal(
                        doc,
                        set(candidate.witness_node_ids),
                        claim_id=str(candidate.claim_id),
                        max_targets=max(1, int(science_tool_max_targets)),
                        reference_ids=candidate.reference_ids,
                    )
                    not_reviewed = _normalize_science_tool_gate_review(
                        {
                            "keep_for_science_tool_qa": False,
                            "science_tool_necessity": "incidental",
                            "claim_relevance": "weak",
                            "tool_input_status": "missing",
                            "expected_artifact_strength": "weak",
                            "leakage_risk": "high",
                            "tool_family": "mixed_science",
                            "required_inputs": [],
                            "expected_operations": [],
                            "expected_tool_outputs": [],
                            "why_science_tool_needed": "",
                            "risk_flags": ["not_reviewed_by_science_tool_gate"],
                            "reason": "Candidate was not reviewed by the science-tool gate and cannot be routed to science-tool QA.",
                        }
                    )
                    code_audit_signal = _code_audit_signal_with_science_tool_gate(code_audit_signal, science_signal, not_reviewed)
            elif code_gate_active:
                if isinstance(gate_meta, dict):
                    code_audit_signal = deepcopy(gate_meta.get("code_audit_signal") or {})
                else:
                    broad_signal = _code_audit_broad_candidate_signal(
                        doc,
                        set(candidate.witness_node_ids),
                        strict_signal=code_audit_signal,
                    )
                    not_reviewed = _normalize_code_audit_llm_gate_review(
                        {
                            "keep_for_code_qa": False,
                            "code_necessity": "incidental",
                            "claim_relevance": "weak",
                            "visible_only_sufficiency": "insufficient",
                            "leakage_risk": "high",
                            "suggested_tool_families": [],
                            "required_inputs": [],
                            "expected_operations": [],
                            "why_not_visible_only": "",
                            "risk_flags": ["not_reviewed_by_llm_gate"],
                            "reason": "Candidate was not reviewed by the LLM gate and cannot be routed to code-aware QA.",
                        }
                    )
                    code_audit_signal = _code_audit_signal_with_llm_gate(code_audit_signal, broad_signal, not_reviewed)
            if resolved_qa_mode == _QA_MODE_CODE_AUDIT and not bool(code_audit_signal["is_code_audit_candidate"]):
                continue
            candidate_meta = {
                **candidate.to_dict(),
                "selection_mode": "diverse_claim_witness",
            }
            if resolved_qa_mode in {_QA_MODE_CODE_AUDIT, _QA_MODE_MIXED_CODE_AUDIT}:
                candidate_meta["code_audit_signal"] = code_audit_signal
                if code_gate_active and isinstance(gate_meta, dict):
                    candidate_meta["code_audit_broad_signal"] = deepcopy(gate_meta.get("code_audit_broad_signal") or {})
                    candidate_meta["code_audit_llm_gate"] = deepcopy(gate_meta.get("code_audit_llm_gate") or {})
                if science_gate_active and isinstance(gate_meta, dict):
                    candidate_meta["science_tool_signal"] = deepcopy(gate_meta.get("science_tool_signal") or {})
                    candidate_meta["science_tool_gate"] = deepcopy(gate_meta.get("science_tool_gate") or {})
                    candidate_meta["science_tool_candidate_source"] = str(gate_meta.get("candidate_source") or "")
            candidate_specs.append(
                {
                    "candidate_id": f"candidate_{idx:02d}",
                    "ids": ids,
                    "proven": compute_proven_conjunction(ids, doc),
                    "focal": candidate.claim_id,
                    "witness": set(candidate.witness_node_ids),
                    "meta": candidate_meta,
                }
            )

    if resolved_qa_mode == _QA_MODE_CODE_AUDIT:
        _validate_code_audit_materials(doc, candidate_specs)

    root_out: dict[str, Any] = {}
    if code_gate_requested:
        root_out["code_audit_llm_gate"] = {
            "requested": True,
            "enabled": code_gate_active,
            "skipped_reason": "" if code_gate_active else "skip_llm",
            "max_reviewed_candidates_requested": max(0, int(code_audit_llm_max_candidates)),
            "max_reviewed_candidates": int(
                gate_run_meta.get("rule_recall_limit", max(0, int(code_audit_llm_max_candidates)))
            ),
            "candidate_source": str(gate_run_meta.get("candidate_source") or ""),
            "main_sampled_candidate_count": int(gate_run_meta.get("main_sampled_candidate_count") or 0),
            "rule_recall_limit": int(gate_run_meta.get("rule_recall_limit") or 0),
            "rule_recalled_candidate_count": int(
                gate_run_meta["rule_recalled_candidate_count"]
                if "rule_recalled_candidate_count" in gate_run_meta
                else len(gate_trace)
            ),
            "final_code_qa_limit": int(gate_run_meta.get("final_code_qa_limit") or 0),
            "selected_code_qa_candidate_count": int(gate_run_meta.get("selected_code_qa_candidate_count") or 0),
            "ordinary_fallback_enabled": bool(gate_run_meta.get("ordinary_fallback_enabled", False)),
            "reviewed_candidate_count": len(gate_trace),
            "accepted_candidate_count": sum(1 for item in gate_trace if bool(item.get("gate_passed"))),
            "reviews": deepcopy(gate_trace),
        }
        root_out["code_audit_llm_gate_usage"] = summarize_llm_token_usage(gate_token_calls)
    if science_gate_requested:
        science_gate_error_count = sum(
            1
            for item in gate_trace
            if str(item.get("review_status") or ((item.get("review") or {}).get("review_status") or "")).lower() == "error"
        )
        science_gate_rejected_count = sum(
            1
            for item in gate_trace
            if not bool(item.get("gate_passed"))
            and str(item.get("review_status") or ((item.get("review") or {}).get("review_status") or "")).lower()
            != "error"
        )
        root_out["science_tool_gate"] = {
            "requested": True,
            "enabled": science_gate_active,
            "skipped_reason": "" if science_gate_active else "skip_llm",
            "max_reviewed_candidates_requested": max(0, int(science_tool_max_candidates)),
            "max_reviewed_candidates": int(
                gate_run_meta.get("rule_recall_limit", max(0, int(science_tool_max_candidates)))
            ),
            "candidate_source": str(gate_run_meta.get("candidate_source") or ""),
            "main_sampled_candidate_count": int(gate_run_meta.get("main_sampled_candidate_count") or 0),
            "rule_recall_limit": int(gate_run_meta.get("rule_recall_limit") or 0),
            "rule_recalled_candidate_count": int(
                gate_run_meta["rule_recalled_candidate_count"]
                if "rule_recalled_candidate_count" in gate_run_meta
                else len(gate_trace)
            ),
            "strong_executable_candidate_count": int(gate_run_meta.get("strong_executable_candidate_count") or 0),
            "schema_only_filtered_candidate_count": int(gate_run_meta.get("schema_only_filtered_candidate_count") or 0),
            "augmented_candidate_review_count": int(gate_run_meta.get("augmented_candidate_review_count") or 0),
            "final_science_tool_qa_limit": int(gate_run_meta.get("final_code_qa_limit") or 0),
            "selected_science_tool_qa_candidate_count": int(
                gate_run_meta.get("selected_science_tool_qa_candidate_count")
                or gate_run_meta.get("selected_code_qa_candidate_count")
                or 0
            ),
            "ordinary_fallback_enabled": bool(gate_run_meta.get("ordinary_fallback_enabled", False)),
            "reviewed_candidate_count": len(gate_trace),
            "accepted_candidate_count": sum(1 for item in gate_trace if bool(item.get("gate_passed"))),
            "error_candidate_count": science_gate_error_count,
            "rejected_candidate_count": science_gate_rejected_count,
            "tool_execution": {
                "enabled": science_gate_active,
                "web_retrieval_enabled": bool(science_tool_enable_web),
                "max_targets_per_candidate": max(1, int(science_tool_max_targets)),
            },
            "reviews": deepcopy(gate_trace),
        }
        root_out["science_tool_gate_usage"] = summarize_llm_token_usage(gate_token_calls)
    evidence_dialogue_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    transition_bridge_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    candidates: list[dict[str, Any]] = []
    science_tool_artifact_usable_count = 0
    science_tool_artifact_rejections: list[dict[str, Any]] = []
    for spec in candidate_specs:
        candidate_out = _build_candidate_output(
            source_graph=str(graph_path_resolved),
            doc=doc,
            resolved_discipline=resolved_discipline,
            prompt_profile=prompt_profile,
            ids=spec["ids"],
            proven=spec["proven"],
            focal=spec["focal"],
            witness=spec["witness"],
            candidate_id=spec["candidate_id"],
            candidate_meta=spec["meta"],
            eff_rlo=eff_rlo,
            eff_rhi=eff_rhi,
        )
        candidate_mode = _candidate_qa_mode(resolved_qa_mode, candidate_out)
        _apply_qa_mode_payload(candidate_out, qa_mode=candidate_mode)
        candidate_signal = (candidate_out.get("candidate_selection") or {}).get("code_audit_signal")
        if (
            isinstance(candidate_signal, dict)
            and bool(candidate_signal.get("science_tool_audit"))
            and bool(candidate_signal.get("science_tool_gate_passed"))
        ):
            _attach_science_tool_artifacts(
                candidate_out,
                enable_web=bool(science_tool_enable_web),
                max_targets=max(1, int(science_tool_max_targets)),
                timeout=float(science_tool_timeout),
            )
            review = candidate_out.get("science_tool_artifact_review")
            if isinstance(review, dict) and bool(review.get("usable_for_science_tool_qa")):
                science_tool_artifact_usable_count += 1
            elif science_gate_active:
                science_tool_artifact_rejections.append(
                    {
                        "candidate_id": str(candidate_out.get("candidate_id") or ""),
                        "claim_id": str(candidate_out.get("focal_claim_id") or ""),
                        "artifact_review": deepcopy(review) if isinstance(review, dict) else {},
                    }
                )
                continue
        with collect_llm_token_usage() as candidate_token_calls:
            if not skip_llm:
                qa_ids = [str(item) for item in candidate_out.get("selected_reference_ids") or []]
                qa_doc = _candidate_doc_for_llm(doc, candidate_out)
                qa_doc["qa_mode"] = candidate_mode
                if "code_execution_contract" in candidate_out:
                    qa_doc["code_execution_contract"] = deepcopy(candidate_out["code_execution_contract"])
                if "science_tool_execution_artifact" in candidate_out:
                    qa_doc["science_tool_execution_artifact"] = deepcopy(candidate_out["science_tool_execution_artifact"])
                    qa_doc["science_tool_artifact_review"] = deepcopy(candidate_out.get("science_tool_artifact_review") or {})
                candidate_out = _run_llm_for_candidate(
                    candidate_out,
                    qa_doc,
                    ids=qa_ids,
                    resolved_discipline=resolved_discipline,
                    model=model,
                    micro_question_samples=micro_question_samples,
                    skip_standard_answer=skip_standard_answer,
                    evidence_dialogue_cache=evidence_dialogue_cache,
                    transition_bridge_cache=transition_bridge_cache,
                )
        candidate_out["llm_token_usage"] = summarize_llm_token_usage(candidate_token_calls)
        _assert_no_reference_leaks(candidate_out, spec["ids"])
        candidates.append(candidate_out)

    root_out["question_candidates"] = candidates
    if "science_tool_gate" in root_out:
        root_out["science_tool_gate"]["artifact_usable_candidate_count"] = science_tool_artifact_usable_count
        root_out["science_tool_gate"]["generated_candidate_count"] = sum(
            1 for candidate in candidates if not bool(candidate.get("science_tool_artifact_rejected"))
        )
        root_out["science_tool_gate"]["artifact_rejections"] = science_tool_artifact_rejections
    _assert_no_reference_leaks(root_out, [ref_id for spec in candidate_specs for ref_id in spec["ids"]])
    return root_out


def run_pipeline(
    graph_path: Path | str,
    *,
    discipline: str,
    figure_ids: list[str] | None,
    n_figures: tuple[int, int] = (2, 8),
    skip_llm: bool = False,
    skip_standard_answer: bool = False,
    model: str | None = None,
    ref_count_min: int | None = None,
    ref_count_max: int | None = None,
    micro_question_samples: int = 3,
    qa_mode: str = _QA_MODE_DEFAULT,
    code_audit_llm_gate: bool = False,
    code_audit_llm_max_candidates: int = _DEFAULT_CODE_AUDIT_LLM_GATE_MAX_CANDIDATES,
    science_tool_gate: bool = False,
    science_tool_max_candidates: int = _DEFAULT_SCIENCE_TOOL_GATE_MAX_CANDIDATES,
    science_tool_enable_web: bool = False,
    science_tool_max_targets: int = 12,
    science_tool_timeout: float = 30.0,
) -> dict[str, Any]:
    """Run QA construction and include provider-reported LLM token usage."""
    return _run_pipeline_impl(
        graph_path,
        discipline=discipline,
        figure_ids=figure_ids,
        n_figures=n_figures,
        skip_llm=skip_llm,
        skip_standard_answer=skip_standard_answer,
        model=model,
        ref_count_min=ref_count_min,
        ref_count_max=ref_count_max,
        micro_question_samples=micro_question_samples,
        qa_mode=qa_mode,
        code_audit_llm_gate=code_audit_llm_gate,
        code_audit_llm_max_candidates=code_audit_llm_max_candidates,
        science_tool_gate=science_tool_gate,
        science_tool_max_candidates=science_tool_max_candidates,
        science_tool_enable_web=science_tool_enable_web,
        science_tool_max_targets=science_tool_max_targets,
        science_tool_timeout=science_tool_timeout,
    )

__all__ = ["run_pipeline"]
