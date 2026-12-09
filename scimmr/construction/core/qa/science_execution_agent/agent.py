"""Science execution agent for frozen retrieval and code-execution traces.

The agent is deterministic: it receives an already accepted science-tool plan,
retrieves concrete inputs, runs the configured science-tool adapter, and emits
a frozen trace of what was retrieved and what code path was executed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from scimmr.construction.core.qa.retrieval_adapter import (
    RetrievalResult,
    RetrievalTarget,
    retrieve_target,
)
from scimmr.construction.core.qa.science_tool_adapter import run_science_tools_on_retrieval_artifact

Retriever = Callable[[RetrievalTarget], list[RetrievalResult]]
ScienceToolRunner = Callable[[dict[str, Any]], dict[str, Any]]


_OPERATION_CODE_REFERENCES: dict[str, dict[str, str]] = {
    "rdkit_parse_pubchem_smiles": {
        "code_path": "scimmr/construction/core/qa/science_tool_adapter.py",
        "entrypoint": "_run_rdkit_pubchem",
        "code_summary": "Parse retrieved PubChem SMILES and compute RDKit molecular descriptors.",
    },
    "sequence_fasta_summary": {
        "code_path": "scimmr/construction/core/qa/science_tool_adapter.py",
        "entrypoint": "_run_biopython_or_basic_fasta",
        "code_summary": "Parse retrieved FASTA text and summarize sequence length, alphabet, and optional Biopython molecular weight.",
    },
    "pymatgen_composition_parse": {
        "code_path": "scimmr/construction/core/qa/science_tool_adapter.py",
        "entrypoint": "_run_pymatgen_formula",
        "code_summary": "Parse material formula with pymatgen Composition and summarize element amounts.",
    },
    "scipy_peak_summary": {
        "code_path": "scimmr/construction/core/qa/science_tool_adapter.py",
        "entrypoint": "_run_spectrum_text",
        "code_summary": "Parse two-column spectrum text and run scipy.signal.find_peaks.",
    },
    "rruff_context_links": {
        "code_path": "scimmr/construction/core/qa/science_tool_adapter.py",
        "entrypoint": "_run_rruff_context",
        "code_summary": "Summarize retrieved RRUFF context links; this is not a strong spectroscopy execution result.",
    },
    "astropy_parse_sdss_identifier": {
        "code_path": "scimmr/construction/core/qa/science_tool_adapter.py",
        "entrypoint": "_run_astropy_sdss_object",
        "code_summary": "Parse SDSS J-name sexagesimal coordinates with astropy SkyCoord.",
    },
}


def _paper_local_retrieval_result(target: RetrievalTarget) -> RetrievalResult:
    return RetrievalResult(
        target=asdict(target),
        status="ok",
        source="paper_local_target",
        data=None,
    )


def _payload_profile(data: Any) -> dict[str, Any]:
    if isinstance(data, str):
        return {"payload_type": "text", "payload_size": len(data), "payload_preview": data[:240]}
    if isinstance(data, list):
        return {"payload_type": "list", "payload_size": len(data), "payload_preview": data[:3]}
    if isinstance(data, dict):
        return {"payload_type": "dict", "payload_size": len(data), "payload_keys": list(data)[:12]}
    if data is None:
        return {"payload_type": "none", "payload_size": 0}
    return {"payload_type": type(data).__name__, "payload_size": 0}


def _retrieval_trace_entry(result: dict[str, Any]) -> dict[str, Any]:
    target = result.get("target") if isinstance(result.get("target"), dict) else {}
    return {
        "target_type": str(target.get("target_type") or ""),
        "query": str(target.get("query") or ""),
        "source_hint": str(target.get("source_hint") or ""),
        "status": str(result.get("status") or ""),
        "source": str(result.get("source") or ""),
        "url": str(result.get("url") or ""),
        "error": str(result.get("error") or "")[:500],
        **_payload_profile(result.get("data")),
    }


def _compact_result_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    compact: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, list):
            compact[key] = value[:5]
        elif isinstance(value, dict):
            compact[key] = dict(list(value.items())[:8])
        else:
            compact[key] = value
        if len(compact) >= 8:
            break
    return compact


def _execution_trace_entry(result: dict[str, Any]) -> dict[str, Any]:
    target = result.get("target") if isinstance(result.get("target"), dict) else {}
    operation = str(result.get("operation") or "")
    code_ref = _OPERATION_CODE_REFERENCES.get(
        operation,
        {
            "code_path": "scimmr/construction/core/qa/science_tool_adapter.py",
            "entrypoint": "run_science_tools_on_retrieval_artifact",
            "code_summary": "Dispatch retrieval result to the matching science-tool operation.",
        },
    )
    return {
        "tool_family": str(result.get("tool_family") or ""),
        "operation": operation,
        "status": str(result.get("status") or ""),
        "target_type": str(target.get("target_type") or ""),
        "query": str(target.get("query") or ""),
        "code_trace": code_ref,
        "result": _compact_result_payload(result.get("result")),
        "error": str(result.get("error") or "")[:500],
    }


def _build_retrieval_artifact(
    *,
    candidate: dict[str, Any],
    targets: list[RetrievalTarget],
    retrieval_results: list[dict[str, Any]],
    enable_web: bool,
) -> dict[str, Any]:
    return {
        "artifact_type": "code_audit_retrieval_artifact",
        "source_graph": str(candidate.get("source_graph") or ""),
        "accepted_only": True,
        "enable_web": enable_web,
        "candidate_count": 1,
        "candidates": [
            {
                "claim_id": str(candidate.get("focal_claim_id") or ""),
                "reference_count": len(candidate.get("selected_reference_ids") or []),
                "target_count": len(targets),
                "targets": [asdict(target) for target in targets],
                "results": retrieval_results,
            }
        ],
        "source_policy": {
            "retrieval_only": True,
            "not_an_oracle": True,
            "requires_frozen_review_before_qa": True,
        },
    }


def _build_trace_artifact(
    *,
    candidate: dict[str, Any],
    plan_artifact: dict[str, Any],
    retrieval_artifact: dict[str, Any],
    science_artifact: dict[str, Any],
    enable_web: bool,
) -> dict[str, Any]:
    retrieval_results = [
        result
        for retrieval_candidate in retrieval_artifact.get("candidates") or []
        if isinstance(retrieval_candidate, dict)
        for result in retrieval_candidate.get("results") or []
        if isinstance(result, dict)
    ]
    science_results = [
        result
        for science_candidate in science_artifact.get("candidates") or []
        if isinstance(science_candidate, dict)
        for result in science_candidate.get("science_results") or []
        if isinstance(result, dict)
    ]
    ok_retrieval_count = sum(1 for result in retrieval_results if result.get("status") == "ok")
    ok_execution_count = sum(1 for result in science_results if result.get("status") == "ok")
    return {
        "artifact_type": "science_execution_agent_trace",
        "agent_name": "deterministic_science_execution_agent",
        "agent_version": 1,
        "claim_id": str(candidate.get("focal_claim_id") or ""),
        "tool_family": str(plan_artifact.get("tool_family") or ""),
        "enable_web": enable_web,
        "retrieval_attempt_count": len(retrieval_results),
        "retrieval_success_count": ok_retrieval_count,
        "execution_attempt_count": len(science_results),
        "execution_success_count": ok_execution_count,
        "agent_status": "execution_completed" if ok_execution_count else "no_successful_execution",
        "plan": {
            "tool_reasoning_role": str(plan_artifact.get("tool_reasoning_role") or ""),
            "subgraph_integration": str(plan_artifact.get("subgraph_integration") or ""),
            "tool_dependent_intermediate_conclusion": str(
                plan_artifact.get("tool_dependent_intermediate_conclusion") or ""
            ).strip(),
            "expected_operations": list(plan_artifact.get("expected_operations") or [])[:8],
        },
        "retrieval_trace": [_retrieval_trace_entry(result) for result in retrieval_results],
        "execution_trace": [_execution_trace_entry(result) for result in science_results],
        "source_policy": {
            "trace_is_frozen_before_qa_generation": True,
            "agent_does_not_decide_final_claim": True,
            "review_required_for_qa_use": True,
        },
    }


def run_science_execution_agent(
    *,
    candidate: dict[str, Any],
    plan_artifact: dict[str, Any],
    targets: list[RetrievalTarget],
    enable_web: bool,
    timeout: float,
    retriever: Retriever | None = None,
    science_tool_runner: ScienceToolRunner | None = None,
) -> dict[str, Any]:
    """Retrieve inputs, run science tools, and return frozen artifacts plus trace."""

    resolved_retriever = retriever or (lambda target: retrieve_target(target, timeout=timeout))
    resolved_runner = science_tool_runner or run_science_tools_on_retrieval_artifact

    retrieval_results: list[dict[str, Any]] = []
    if enable_web:
        for target in targets:
            retrieval_results.extend(asdict(result) for result in resolved_retriever(target))
    else:
        retrieval_results.extend(asdict(_paper_local_retrieval_result(target)) for target in targets)

    retrieval_artifact = _build_retrieval_artifact(
        candidate=candidate,
        targets=targets,
        retrieval_results=retrieval_results,
        enable_web=enable_web,
    )
    science_artifact = resolved_runner(retrieval_artifact)
    trace_artifact = _build_trace_artifact(
        candidate=candidate,
        plan_artifact=plan_artifact,
        retrieval_artifact=retrieval_artifact,
        science_artifact=science_artifact,
        enable_web=enable_web,
    )
    return {
        "code_audit_retrieval_artifact": retrieval_artifact,
        "science_tool_execution_artifact": science_artifact,
        "science_execution_trace_artifact": trace_artifact,
    }
