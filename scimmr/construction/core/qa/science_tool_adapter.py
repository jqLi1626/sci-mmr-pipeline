"""Run optional science-tool checks over retrieval artifacts.

The adapter consumes frozen retrieval artifacts and produces a second frozen
artifact with actual tool outputs. It is deliberately not part of default QA.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import importlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class ScienceToolResult:
    tool_family: str
    operation: str
    status: str
    target: dict[str, Any]
    result: dict[str, Any] = field(default_factory=dict)
    error: str = ""


def _optional_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def _clean_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _parse_pubchem_property_rows(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, dict):
        return []
    table = data.get("PropertyTable")
    if not isinstance(table, dict):
        return []
    rows = table.get("Properties")
    return [row for row in rows or [] if isinstance(row, dict)]


def _run_rdkit_pubchem(result: dict[str, Any]) -> ScienceToolResult:
    target = result.get("target") if isinstance(result.get("target"), dict) else {}
    Chem = _optional_import("rdkit.Chem")
    Descriptors = _optional_import("rdkit.Chem.Descriptors")
    if Chem is None or Descriptors is None:
        return ScienceToolResult(
            "molecular_chemistry",
            "rdkit_parse_pubchem_smiles",
            "skipped",
            target,
            error="RDKit is not installed",
        )
    rows = _parse_pubchem_property_rows(result.get("data"))
    outputs: list[dict[str, Any]] = []
    for row in rows:
        smiles = row.get("CanonicalSMILES") or row.get("IsomericSMILES")
        if not smiles:
            continue
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            outputs.append({"cid": row.get("CID"), "smiles": smiles, "parse_ok": False})
            continue
        outputs.append(
            {
                "cid": row.get("CID"),
                "molecular_formula": row.get("MolecularFormula"),
                "canonical_smiles": row.get("CanonicalSMILES"),
                "inchi_key": row.get("InChIKey"),
                "parse_ok": True,
                "heavy_atom_count": int(mol.GetNumHeavyAtoms()),
                "ring_count": int(Descriptors.RingCount(mol)),
                "exact_mol_wt": round(float(Descriptors.ExactMolWt(mol)), 6),
            }
        )
    status = "ok" if outputs else "error"
    return ScienceToolResult(
        "molecular_chemistry",
        "rdkit_parse_pubchem_smiles",
        status,
        target,
        result={"molecules": outputs},
        error="" if outputs else "No PubChem SMILES rows were available",
    )


def _parse_fasta(text: str) -> tuple[str, str]:
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    if not lines or not lines[0].startswith(">"):
        return "", ""
    header = lines[0][1:]
    sequence = "".join(line for line in lines[1:] if not line.startswith(">"))
    return header, sequence


def _run_biopython_or_basic_fasta(result: dict[str, Any]) -> ScienceToolResult:
    target = result.get("target") if isinstance(result.get("target"), dict) else {}
    header, sequence = _parse_fasta(str(result.get("data") or ""))
    if not sequence:
        return ScienceToolResult(
            "sequence_biology",
            "sequence_fasta_summary",
            "error",
            target,
            error="No FASTA sequence was available",
        )
    SeqUtils = _optional_import("Bio.SeqUtils")
    molecular_weight = None
    if SeqUtils is not None:
        try:
            molecular_weight = round(float(SeqUtils.molecular_weight(sequence, seq_type="protein")), 4)
        except Exception:
            molecular_weight = None
    alphabet = sorted(set(sequence))
    result_payload = {
        "header": header,
        "length": len(sequence),
        "alphabet": alphabet,
        "ambiguous_symbol_count": sum(1 for char in sequence if char not in "ACDEFGHIKLMNPQRSTVWY"),
    }
    if molecular_weight is not None:
        result_payload["biopython_molecular_weight"] = molecular_weight
    return ScienceToolResult(
        "sequence_biology",
        "sequence_fasta_summary",
        "ok",
        target,
        result=result_payload,
    )


def _run_pymatgen_formula(target: dict[str, Any]) -> ScienceToolResult:
    Composition = None
    module = _optional_import("pymatgen.core")
    if module is not None:
        Composition = getattr(module, "Composition", None)
    if Composition is None:
        return ScienceToolResult(
            "materials_chemistry",
            "pymatgen_composition_parse",
            "skipped",
            target,
            error="pymatgen is not installed",
        )
    formula = _clean_text(target.get("query"))
    try:
        comp = Composition(formula)
        return ScienceToolResult(
            "materials_chemistry",
            "pymatgen_composition_parse",
            "ok",
            target,
            result={
                "input_formula": formula,
                "reduced_formula": comp.reduced_formula,
                "alphabetical_formula": comp.alphabetical_formula,
                "anonymous_formula": comp.anonymized_formula,
                "num_atoms": float(comp.num_atoms),
                "elements": [str(element) for element in comp.elements],
                "element_amounts": {str(element): float(amount) for element, amount in comp.get_el_amt_dict().items()},
            },
        )
    except Exception as exc:
        return ScienceToolResult(
            "materials_chemistry",
            "pymatgen_composition_parse",
            "error",
            target,
            error=str(exc),
        )


def parse_two_column_spectrum(text: str) -> np.ndarray:
    rows: list[tuple[float, float]] = []
    for line in str(text or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = re.split(r"[\s,;]+", stripped)
        if len(parts) < 2:
            continue
        try:
            x = float(parts[0])
            y = float(parts[1])
        except ValueError:
            continue
        rows.append((x, y))
    return np.asarray(rows, dtype=float)


def summarize_spectrum_array(array: np.ndarray, *, prominence_fraction: float = 0.05) -> dict[str, Any]:
    if array.ndim != 2 or array.shape[1] < 2 or array.shape[0] < 3:
        raise ValueError("spectrum must have at least three two-column rows")
    x = array[:, 0]
    y = array[:, 1]
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if len(x) < 3:
        raise ValueError("spectrum has too few finite rows")
    y_range = float(np.nanmax(y) - np.nanmin(y))
    prominence = max(1e-12, y_range * prominence_fraction)
    peak_indices, props = signal.find_peaks(y, prominence=prominence)
    peaks = [
        {
            "x": round(float(x[idx]), 6),
            "intensity": round(float(y[idx]), 6),
            "prominence": round(float(props.get("prominences", [])[pos]), 6)
            if "prominences" in props
            else None,
        }
        for pos, idx in enumerate(peak_indices[:50])
    ]
    return {
        "point_count": int(len(x)),
        "x_min": round(float(np.nanmin(x)), 6),
        "x_max": round(float(np.nanmax(x)), 6),
        "intensity_min": round(float(np.nanmin(y)), 6),
        "intensity_max": round(float(np.nanmax(y)), 6),
        "peak_count": int(len(peak_indices)),
        "peaks_preview": peaks,
        "prominence_fraction": prominence_fraction,
    }


def _run_spectrum_text(result: dict[str, Any]) -> ScienceToolResult:
    target = result.get("target") if isinstance(result.get("target"), dict) else {}
    data = result.get("data")
    if not isinstance(data, str):
        return ScienceToolResult(
            "spectroscopy",
            "scipy_peak_summary",
            "skipped",
            target,
            error="No text spectrum payload was available",
        )
    try:
        array = parse_two_column_spectrum(data)
        summary = summarize_spectrum_array(array)
        return ScienceToolResult("spectroscopy", "scipy_peak_summary", "ok", target, result=summary)
    except Exception as exc:
        return ScienceToolResult("spectroscopy", "scipy_peak_summary", "error", target, error=str(exc))


def _run_rruff_context(result: dict[str, Any]) -> ScienceToolResult:
    target = result.get("target") if isinstance(result.get("target"), dict) else {}
    data = result.get("data") if isinstance(result.get("data"), dict) else {}
    organic = data.get("organic") if isinstance(data, dict) else []
    links = [
        row.get("link")
        for row in organic or []
        if isinstance(row, dict) and "rruff" in str(row.get("link") or "").lower()
    ]
    return ScienceToolResult(
        "spectroscopy",
        "rruff_context_links",
        "ok" if links else "skipped",
        target,
        result={
            "rruff_link_count": len(links),
            "rruff_links": links[:8],
            "note": "Context links only. Downloadable spectrum files require a direct text payload or a separate RRUFF bulk-data resolver.",
        },
        error="" if links else "No RRUFF links were found in retrieval result",
    )


def _split_sexagesimal_digits(value: str) -> tuple[str, str, str]:
    compact = str(value or "").strip()
    if len(compact) < 4:
        raise ValueError(f"sexagesimal value is too short: {value!r}")
    first = compact[:2]
    second = compact[2:4]
    third = compact[4:] or "0"
    return first, second, third


def _run_astropy_sdss_object(target: dict[str, Any]) -> ScienceToolResult:
    coordinates = _optional_import("astropy.coordinates")
    if coordinates is None:
        return ScienceToolResult(
            "astronomy",
            "astropy_parse_sdss_identifier",
            "skipped",
            target,
            error="astropy is not installed",
        )
    query = _clean_text(target.get("query"))
    match = re.search(r"\bSDSS\s+J([0-9.]+)([+-])([0-9.]+)\b", query, flags=re.IGNORECASE)
    if not match:
        return ScienceToolResult(
            "astronomy",
            "astropy_parse_sdss_identifier",
            "error",
            target,
            error="SDSS J-name did not contain parseable sexagesimal coordinates",
        )
    try:
        ra_h, ra_m, ra_s = _split_sexagesimal_digits(match.group(1))
        dec_d, dec_m, dec_s = _split_sexagesimal_digits(match.group(3))
        coord = coordinates.SkyCoord(
            f"{ra_h}h{ra_m}m{ra_s}s {match.group(2)}{dec_d}d{dec_m}m{dec_s}s",
            frame="icrs",
        )
        return ScienceToolResult(
            "astronomy",
            "astropy_parse_sdss_identifier",
            "ok",
            target,
            result={
                "input_object": query,
                "frame": "icrs",
                "ra_deg": round(float(coord.ra.deg), 8),
                "dec_deg": round(float(coord.dec.deg), 8),
                "ra_hms": f"{ra_h}:{ra_m}:{ra_s}",
                "dec_dms": f"{match.group(2)}{dec_d}:{dec_m}:{dec_s}",
            },
        )
    except Exception as exc:
        return ScienceToolResult(
            "astronomy",
            "astropy_parse_sdss_identifier",
            "error",
            target,
            error=str(exc),
        )


def run_science_tools_on_retrieval_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for candidate in artifact.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        results: list[dict[str, Any]] = []
        for retrieval in candidate.get("results") or []:
            if not isinstance(retrieval, dict):
                continue
            target = retrieval.get("target") if isinstance(retrieval.get("target"), dict) else {}
            target_type = str(target.get("target_type") or "")
            source = str(retrieval.get("source") or "")
            if target_type in {"pubchem_cid", "inchi", "compound_name"} and retrieval.get("status") == "ok":
                results.append(asdict(_run_rdkit_pubchem(retrieval)))
            elif target_type == "uniprot_accession" and retrieval.get("status") == "ok":
                results.append(asdict(_run_biopython_or_basic_fasta(retrieval)))
            elif target_type == "material_formula":
                results.append(asdict(_run_pymatgen_formula(target)))
            elif target_type == "spectrum_text" or source.lower() in {
                "spectrum_text",
                "local_spectrum",
                "rruff_spectrum_text",
            }:
                results.append(asdict(_run_spectrum_text(retrieval)))
            elif target_type == "rruff_raman_query":
                results.append(asdict(_run_rruff_context(retrieval)))
            elif target_type == "sdss_object":
                results.append(asdict(_run_astropy_sdss_object(target)))
        candidates.append(
            {
                "claim_id": candidate.get("claim_id"),
                "science_result_count": len(results),
                "science_results": results,
            }
        )
    return {
        "artifact_type": "code_audit_science_tool_artifact",
        "source_retrieval_artifact": artifact.get("source_graph", ""),
        "retrieval_artifact_type": artifact.get("artifact_type", ""),
        "candidate_count": len(candidates),
        "candidates": candidates,
        "source_policy": {
            "tool_outputs_are_supporting_evidence": True,
            "not_an_oracle_without_review": True,
            "default_qa_unchanged": True,
        },
    }


def run_science_tools_from_file(path: Path) -> dict[str, Any]:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    return run_science_tools_on_retrieval_artifact(artifact)
