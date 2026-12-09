from __future__ import annotations

import unittest
from pathlib import Path
import json
import tempfile
from unittest.mock import patch

from scimmr.construction.core.qa.constants import (
    QUESTION_RUBRIC_DIMENSION_WEIGHTS,
    QUESTION_RUBRIC_PASSING_SCORE,
)
from scimmr.construction.core.qa.pipeline import (
    _candidate_gate_payload,
    _code_audit_broad_candidate_signal,
    _code_audit_candidate_signal,
    _normalize_science_tool_gate_review,
    _select_mixed_candidates_with_science_tool_gate,
    _science_tool_artifact_review,
    _science_tool_candidate_signal,
    _science_tool_gate_payload,
    run_pipeline,
)
from scimmr.construction.core.qa.subgraph import ClaimWitnessCandidate
from scimmr.construction.tests.qa_fixtures import sample_doc, sample_gold_derivation, sample_proven


def rubric(
    *,
    anchor_quality: int,
    reasoning_quality: int,
    target_specificity: int,
    stem_naturalness: int,
    leakage_quality: int,
    rewrite_recommended: bool,
    summary: str = "Rubric.",
) -> dict:
    score_by_dim = {
        "anchor_coverage": anchor_quality,
        "anchor_localization": anchor_quality,
        "evidence_path_coverage": reasoning_quality,
        "reasoning_dependency": reasoning_quality,
        "target_specificity": target_specificity,
        "stem_naturalness": stem_naturalness,
        "non_leakage": leakage_quality,
        "answer_shaping": leakage_quality,
    }
    dimensions = {}
    for key, score in score_by_dim.items():
        normalized = score / 3
        dimensions[key] = {
            "raw_score": score,
            "max_score": 3,
            "normalized_score": normalized,
            "weight": QUESTION_RUBRIC_DIMENSION_WEIGHTS[key],
        }
    total_weight = sum(QUESTION_RUBRIC_DIMENSION_WEIGHTS.values())
    overall_score = sum(
        item["normalized_score"] * item["weight"]
        for item in dimensions.values()
    ) / total_weight * 100
    payload = {
        "dimensions": dimensions,
        "overall_score": round(overall_score, 3),
        "rewrite_recommended": rewrite_recommended,
        "summary": summary,
        "issues": [],
    }
    if rewrite_recommended:
        payload["issues"].append(
            {
                "dimension": "stem_naturalness",
                "severity": "medium",
                "reason": "Rewrite is recommended by the test rubric.",
                "fix": "Improve the weakest rubric dimension.",
            }
        )
    return payload


class QAPipelineTests(unittest.TestCase):
    def _mixed_gate_doc_and_candidates(self) -> tuple[dict, list[ClaimWitnessCandidate]]:
        doc = sample_doc()
        label = (
            "Raman spectra benchmark evidence with reference spectrum context, peak positions, "
            "computed experimental comparison, deviation metrics, and validation summary."
        )
        for node in doc["nodes"]:
            node["label"] = label
            node["caption_text"] = label
            node["introduction"] = label
        for idx in range(2, 5):
            claim_id = f"claim_gate_{idx}"
            doc["nodes"].append(
                {
                    "id": claim_id,
                    "type": "claim",
                    "label": f"{label} Gate candidate {idx}.",
                    "attributes": {"citation": None},
                }
            )
            doc["edges"].append({"source": claim_id, "target": "claim_pref", "type": "supported_by"})

        base_witness = sample_proven()
        candidates = [
            ClaimWitnessCandidate(
                claim_id="claim_pref",
                witness_node_ids=frozenset(base_witness),
                reference_ids=("figure_ref_1", "table_ref_1"),
                reference_count=2,
                dependency_depth=2,
                node_count=len(base_witness),
                witness_score=(1, 1, 1, 1),
            )
        ]
        for idx in range(2, 5):
            witness = set(base_witness)
            witness.add(f"claim_gate_{idx}")
            candidates.append(
                ClaimWitnessCandidate(
                    claim_id=f"claim_gate_{idx}",
                    witness_node_ids=frozenset(witness),
                    reference_ids=("figure_ref_1", "table_ref_1"),
                    reference_count=2,
                    dependency_depth=idx,
                    node_count=len(witness),
                    witness_score=(1, 1, 1, 1),
                )
            )
        return doc, candidates

    def _passing_gate_review(self) -> dict:
        return {
            "keep_for_code_qa": True,
            "code_necessity": "useful",
            "claim_relevance": "direct",
            "visible_only_sufficiency": "needs_computation",
            "leakage_risk": "low",
            "suggested_tool_families": ["spectral_analysis"],
            "required_inputs": ["selected spectra and deviation evidence"],
            "expected_operations": ["compare peak-deviation evidence"],
            "why_not_visible_only": "The focal validation claim needs computed deviation support.",
            "risk_flags": [],
            "reason": "The supporting computation directly tests the focal spectral claim.",
        }

    def test_candidate_gate_payload_includes_paper_local_code_artifact(self) -> None:
        doc = sample_doc()
        label = (
            "Benchmark table reports accuracy, F1, average margin, held-out split performance, "
            "confidence intervals, and ablation differences across methods and subsets."
        )
        for node in doc["nodes"]:
            if node["id"] in {"figure_ref_1", "table_ref_1", "evidence_a", "evidence_b", "claim_pref"}:
                node["label"] = label
                node["caption_text"] = label
                node["introduction"] = label
        candidate = ClaimWitnessCandidate(
            claim_id="claim_pref",
            witness_node_ids=frozenset(sample_proven()),
            reference_ids=("figure_ref_1", "table_ref_1"),
            reference_count=2,
            dependency_depth=2,
            node_count=len(sample_proven()),
            witness_score=(1, 1, 1, 1),
        )
        strict_signal = _code_audit_candidate_signal(doc, set(candidate.witness_node_ids))
        broad_signal = _code_audit_broad_candidate_signal(
            doc,
            set(candidate.witness_node_ids),
            strict_signal=strict_signal,
        )

        payload = _candidate_gate_payload(doc, candidate, strict_signal, broad_signal)

        artifact = payload["paper_local_code_artifact"]
        self.assertEqual(artifact["artifact_type"], "paper_local_code_support_artifact")
        self.assertEqual(artifact["material_source"], "paper_local_selected_references")
        self.assertIn("benchmark_or_metric", artifact["structured_signal_groups"])
        self.assertIn("uncertainty_or_significance", artifact["structured_signal_groups"])
        self.assertTrue(artifact["candidate_task_hints"])
        self.assertTrue(artifact["expected_checks"])
        self.assertTrue(artifact["source_policy"]["frozen_for_gate_review"])

    def test_run_pipeline_code_audit_adds_code_execution_contract(self) -> None:
        doc = sample_doc()
        doc["nodes"] = [
            {
                **node,
                "label": (
                    "Arrhenius ln(k) versus 1/T linear fit reports activation energy Ea with standard error; "
                    "the table also includes intercept ln(A), rate constant uncertainty, and temperature-window values."
                )
                if node["id"] == "table_ref_1"
                else node.get("label", "")
            }
            for node in doc["nodes"]
        ]
        doc["nodes"].append(
            {
                "id": "evidence_fit",
                "type": "evidence",
                "label": (
                    "The Arrhenius regression fits ln(k) against 1/T and reports Ea with standard error, "
                    "rate-constant uncertainty, intercept ln(A), and sensitivity to a narrower temperature window."
                ),
                "attributes": {"citation": "Table 1"},
            }
        )
        doc["nodes"].append(
            {
                "id": "claim_audit",
                "type": "claim",
                "label": "The reported Ea decrease is treated as a robust Arrhenius fitting signal.",
                "attributes": {"citation": None},
            }
        )
        doc["edges"].extend(
            [
                {"source": "evidence_fit", "target": "table_ref_1", "type": "proven_by"},
                {"source": "claim_audit", "target": "evidence_fit", "type": "supported_by"},
            ]
        )

        with patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=doc):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="chemistry",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
                skip_llm=True,
                qa_mode="code_audit",
            )

        candidate = out["question_candidates"][0]
        self.assertEqual(candidate["qa_mode"], "code_audit")
        self.assertTrue(candidate["code_execution_contract"]["must_be_code_solvable"])
        self.assertIn("fit ln(k) against 1/T for the full Arrhenius window", candidate["code_execution_contract"]["expected_operations"])
        self.assertTrue(candidate["candidate_selection"]["code_audit_signal"]["is_code_audit_candidate"])

    def test_run_pipeline_code_audit_rejects_single_reference_contract(self) -> None:
        doc = sample_doc()
        doc["nodes"] = [
            {
                **node,
                "label": (
                    "Regression/QSAR baseline model reports IC10 prediction error, linear slope, intercept, "
                    "fold differences, and uncertainty versus the previous baseline model."
                )
                if node["id"] == "figure_ref_1"
                else node.get("label", "")
            }
            for node in doc["nodes"]
        ]
        doc["nodes"].append(
            {
                "id": "evidence_qsar_fit",
                "type": "evidence",
                "label": (
                    "The figure gives a linear regression/QSAR baseline fit with slope, intercept, IC10 concentration "
                    "values, percentage error, and comparison against an older baseline."
                ),
                "attributes": {"citation": "Figure 1"},
            }
        )
        doc["nodes"].append(
            {
                "id": "claim_qsar_audit",
                "type": "claim",
                "label": "The revised baseline model is treated as a robust improvement.",
                "attributes": {"citation": None},
            }
        )
        doc["edges"].extend(
            [
                {"source": "evidence_qsar_fit", "target": "figure_ref_1", "type": "proven_by"},
                {"source": "claim_qsar_audit", "target": "evidence_qsar_fit", "type": "supported_by"},
            ]
        )

        with patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=doc):
            with self.assertRaisesRegex(ValueError, "不在允许范围"):
                run_pipeline(
                    Path("argument_graph.json"),
                    discipline="chemistry",
                    figure_ids=["figure_ref_1"],
                    n_figures=(1, 5),
                    skip_llm=True,
                    qa_mode="code_audit",
                )

    def test_run_pipeline_mixed_code_audit_routes_code_candidate(self) -> None:
        doc = sample_doc()
        for node in doc["nodes"]:
            if node["id"] in {"figure_ref_1", "table_ref_1", "evidence_a", "evidence_b", "claim_pref"}:
                node["label"] = (
                    "Benchmark table and figure report accuracy, F1, baseline comparison, ranking, "
                    "uncertainty, model performance, and external validation metrics."
                )
                node["caption_text"] = node["label"]
                node["introduction"] = node["label"]

        with patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=doc):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="computer",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
                skip_llm=True,
                qa_mode="mixed_code_audit",
            )

        candidate = out["question_candidates"][0]
        self.assertEqual(candidate["qa_mode"], "code_audit")
        self.assertTrue(candidate["code_execution_contract"]["must_answer_final_claim"])
        self.assertTrue(candidate["code_execution_contract"]["code_is_supporting_step"])

    def test_run_pipeline_mixed_code_audit_keeps_plain_candidate_default(self) -> None:
        doc = sample_doc()
        replacement_labels = {
            "figure_ref_1": "Microscopy panel showing cell morphology.",
            "table_ref_1": "Descriptive sample inventory table.",
            "evidence_a": "Cells show a rounded morphology in the image.",
            "evidence_b": "The table lists sample annotations without a quantitative comparison.",
            "claim_mid": "The observed cells have a distinct morphology.",
            "claim_pref": "The figure and table describe the same qualitative sample context.",
        }
        for node in doc["nodes"]:
            label = replacement_labels.get(str(node.get("id") or ""))
            if label:
                node["label"] = label
                node["caption_text"] = label
                node["introduction"] = label

        with patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=doc):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="biology",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
                skip_llm=True,
                qa_mode="mixed_code_audit",
            )

        candidate = out["question_candidates"][0]
        self.assertNotIn("qa_mode", candidate)
        self.assertNotIn("code_execution_contract", candidate)

    def test_run_pipeline_mixed_code_audit_without_llm_gate_does_not_call_gate(self) -> None:
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=sample_doc()),
            patch("scimmr.construction.core.qa.pipeline._review_code_audit_candidate_with_llm") as gate_mock,
            patch("scimmr.construction.core.qa.pipeline._run_llm_for_candidate", side_effect=lambda out, *args, **kwargs: out),
        ):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="computer",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
                qa_mode="mixed_code_audit",
            )

        gate_mock.assert_not_called()
        self.assertNotIn("code_audit_llm_gate", out)

    def test_run_pipeline_mixed_code_audit_llm_gate_promotes_broad_science_candidate(self) -> None:
        doc = sample_doc()
        label = (
            "Raman spectra for highlighted compounds with phase context, reference spectrum context, "
            "peak positions, and computed experimental spectral comparison."
        )
        for node in doc["nodes"]:
            if node["id"] in {"figure_ref_1", "table_ref_1", "evidence_a", "evidence_b", "claim_pref"}:
                node["label"] = label
                node["caption_text"] = label
                node["introduction"] = label

        gate_review = {
            "keep_for_code_qa": True,
            "code_necessity": "useful",
            "claim_relevance": "direct",
            "visible_only_sufficiency": "needs_external_context",
            "leakage_risk": "low",
            "suggested_tool_families": ["search", "spectral_analysis"],
            "required_inputs": ["compound identity", "phase context", "peak-deviation evidence"],
            "expected_operations": ["verify phase context", "compare peak-deviation evidence"],
            "why_not_visible_only": "The figure evidence needs external phase context before interpreting the spectra.",
            "risk_flags": [],
            "reason": "The supporting check is directly tied to the focal spectral interpretation.",
        }
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=doc),
            patch("scimmr.construction.core.qa.pipeline.best_focal_claim_and_witness", return_value=("claim_pref", sample_proven())),
            patch("scimmr.construction.core.qa.pipeline._review_code_audit_candidate_with_llm", return_value=gate_review) as gate_mock,
            patch("scimmr.construction.core.qa.pipeline._run_llm_for_candidate", side_effect=lambda out, *args, **kwargs: out),
        ):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="chemistry",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
                qa_mode="mixed_code_audit",
                code_audit_llm_gate=True,
            )

        gate_mock.assert_called_once()
        candidate = out["question_candidates"][0]
        signal = candidate["candidate_selection"]["code_audit_signal"]
        self.assertEqual(candidate["qa_mode"], "code_audit")
        self.assertTrue(signal["llm_gate_passed"])
        self.assertEqual(candidate["code_execution_contract"]["llm_gate_review"]["claim_relevance"], "direct")
        self.assertIn("spectral_analysis", candidate["code_execution_contract"]["suggested_tool_families"])

    def test_run_pipeline_mixed_code_audit_llm_gate_uses_main_sample_half_limit(self) -> None:
        doc, candidates = self._mixed_gate_doc_and_candidates()
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=doc),
            patch("scimmr.construction.core.qa.pipeline.select_diverse_claim_witness_candidates", return_value=candidates) as select_mock,
            patch("scimmr.construction.core.qa.pipeline.enumerate_claim_witness_candidates", side_effect=AssertionError("wide enumerate should not run")) as enum_mock,
            patch("scimmr.construction.core.qa.pipeline._review_code_audit_candidate_with_llm", return_value=self._passing_gate_review()) as gate_mock,
            patch("scimmr.construction.core.qa.pipeline._run_llm_for_candidate", side_effect=lambda out, *args, **kwargs: out),
        ):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="chemistry",
                figure_ids=None,
                n_figures=(2, 5),
                qa_mode="mixed_code_audit",
                code_audit_llm_gate=True,
                code_audit_llm_max_candidates=10,
            )

        select_mock.assert_called_once()
        enum_mock.assert_not_called()
        self.assertEqual(gate_mock.call_count, 4)
        gate_info = out["code_audit_llm_gate"]
        self.assertEqual(gate_info["candidate_source"], "main_select_diverse_claim_witness_candidates")
        self.assertEqual(gate_info["main_sampled_candidate_count"], 4)
        self.assertEqual(gate_info["rule_recall_limit"], 4)
        self.assertEqual(gate_info["final_code_qa_limit"], 2)
        self.assertEqual(gate_info["accepted_candidate_count"], 4)
        self.assertEqual(gate_info["selected_code_qa_candidate_count"], 2)
        self.assertFalse(gate_info["ordinary_fallback_enabled"])
        self.assertEqual(len(out["question_candidates"]), 2)
        self.assertTrue(all(candidate["qa_mode"] == "code_audit" for candidate in out["question_candidates"]))

    def test_run_pipeline_mixed_code_audit_llm_gate_rejects_without_plain_fallback(self) -> None:
        doc, candidates = self._mixed_gate_doc_and_candidates()
        rejected_review = {
            **self._passing_gate_review(),
            "keep_for_code_qa": False,
            "code_necessity": "incidental",
            "visible_only_sufficiency": "sufficient",
            "reason": "The code step is only incidental to the focal claim.",
        }
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=doc),
            patch("scimmr.construction.core.qa.pipeline.select_diverse_claim_witness_candidates", return_value=candidates),
            patch("scimmr.construction.core.qa.pipeline._review_code_audit_candidate_with_llm", return_value=rejected_review) as gate_mock,
            patch("scimmr.construction.core.qa.pipeline._run_llm_for_candidate", side_effect=lambda out, *args, **kwargs: out),
        ):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="chemistry",
                figure_ids=None,
                n_figures=(2, 5),
                qa_mode="mixed_code_audit",
                code_audit_llm_gate=True,
                code_audit_llm_max_candidates=10,
            )

        self.assertEqual(gate_mock.call_count, 4)
        self.assertEqual(out["code_audit_llm_gate"]["accepted_candidate_count"], 0)
        self.assertEqual(out["code_audit_llm_gate"]["selected_code_qa_candidate_count"], 0)
        self.assertFalse(out["code_audit_llm_gate"]["ordinary_fallback_enabled"])
        self.assertEqual(out["question_candidates"], [])

    def test_run_pipeline_science_tool_gate_attaches_tool_artifact_summary(self) -> None:
        doc = sample_doc()
        label = (
            "Li3PO4 Raman RRUFF material formula and reference spectrum context with computed spectrum "
            "peak comparison needed for validating the focal spectral agreement claim."
        )
        for node in doc["nodes"]:
            if node["id"] in {"figure_ref_1", "table_ref_1", "evidence_a", "evidence_b", "claim_pref"}:
                node["label"] = label
                node["caption_text"] = label
                node["introduction"] = label
        gate_review = {
            "keep_for_science_tool_qa": True,
            "science_tool_necessity": "useful",
            "claim_relevance": "direct",
            "tool_reasoning_role": "essential_intermediate",
            "subgraph_integration": "connected",
            "tool_input_status": "paper_local",
            "expected_artifact_strength": "medium",
            "leakage_risk": "low",
            "tool_family": "materials_chemistry",
            "required_inputs": ["Li3PO4 formula and Raman context"],
            "expected_operations": ["parse formula composition and connect it to the spectral evidence"],
            "expected_tool_outputs": ["reduced formula and element composition"],
            "tool_dependent_intermediate_conclusion": (
                "The selected material identity is chemically consistent with the Raman evidence context."
            ),
            "bridge_to_claim": "That material-identity check anchors the Raman sub-evidence used to support the focal claim.",
            "why_science_tool_needed": "The formula parsing result is supporting context for the selected spectral evidence.",
            "risk_flags": [],
            "reason": "The focal claim is directly tied to material-specific Raman evidence.",
        }
        fake_science_artifact = {
            "artifact_type": "code_audit_science_tool_artifact",
            "candidate_count": 1,
            "candidates": [
                {
                    "claim_id": "claim_pref",
                    "science_result_count": 1,
                    "science_results": [
                        {
                            "tool_family": "materials_chemistry",
                            "operation": "pymatgen_composition_parse",
                            "status": "ok",
                            "target": {"target_type": "material_formula", "query": "Li3PO4"},
                            "result": {"reduced_formula": "Li3PO4", "elements": ["Li", "P", "O"], "num_atoms": 8.0},
                            "error": "",
                        }
                    ],
                }
            ],
        }
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=doc),
            patch("scimmr.construction.core.qa.pipeline._review_science_tool_candidate_with_llm", return_value=gate_review) as gate_mock,
            patch("scimmr.construction.core.qa.pipeline.run_science_tools_on_retrieval_artifact", return_value=fake_science_artifact) as tool_mock,
            patch("scimmr.construction.core.qa.pipeline._run_llm_for_candidate", side_effect=lambda out, *args, **kwargs: out),
        ):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="physics",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
                qa_mode="mixed_code_audit",
                science_tool_gate=True,
                science_tool_enable_web=False,
            )

        gate_mock.assert_called_once()
        tool_mock.assert_called_once()
        self.assertIn("science_tool_gate", out)
        self.assertEqual(out["science_tool_gate"]["accepted_candidate_count"], 1)
        self.assertEqual(out["science_tool_gate"]["strong_executable_candidate_count"], 1)
        candidate = out["question_candidates"][0]
        self.assertEqual(candidate["qa_mode"], "code_audit")
        self.assertTrue(candidate["code_execution_contract"]["science_tool_audit"])
        trace = candidate["science_execution_trace_artifact"]
        self.assertEqual(trace["artifact_type"], "science_execution_agent_trace")
        self.assertEqual(trace["agent_status"], "execution_completed")
        self.assertEqual(trace["execution_trace"][0]["code_trace"]["entrypoint"], "_run_pymatgen_formula")
        summary = candidate["code_execution_contract"]["science_tool_execution_artifact_summary"]
        self.assertTrue(summary["usable_for_science_tool_qa"])
        self.assertEqual(summary["artifact_strength"], "medium")
        self.assertEqual(summary["plan_matched_ok_result_count"], 1)
        self.assertEqual(summary["tool_reasoning_role"], "essential_intermediate")
        self.assertEqual(summary["subgraph_integration"], "connected")
        self.assertIn("chemically consistent", summary["tool_dependent_intermediate_conclusion"])
        self.assertIn("Raman sub-evidence", summary["bridge_to_claim"])
        self.assertEqual(summary["tool_results"][0]["operation"], "pymatgen_composition_parse")

    def test_science_tool_gate_accepts_supporting_intermediate_with_bridge(self) -> None:
        review = _normalize_science_tool_gate_review(
            {
                "keep_for_science_tool_qa": False,
                "science_tool_necessity": "useful",
                "claim_relevance": "direct",
                "tool_reasoning_role": "supporting_intermediate",
                "subgraph_integration": "connected",
                "tool_input_status": "paper_local",
                "expected_artifact_strength": "medium",
                "leakage_risk": "medium",
                "tool_family": "spectroscopy",
                "required_inputs": ["Raman peak list for the selected material"],
                "expected_operations": ["summarize peak positions and compare them to the selected reference context"],
                "expected_tool_outputs": ["frozen peak-position summary"],
                "tool_dependent_intermediate_conclusion": "The frozen peak summary supports the spectral sub-evidence used by the subgraph.",
                "bridge_to_claim": "That spectral sub-evidence helps qualify whether the focal claim's assigned material interpretation is supported.",
                "why_science_tool_needed": "The peak evidence must be frozen before QA generation.",
                "risk_flags": [],
                "reason": "The tool result supports a connected intermediate conclusion even though it is not the only deciding step.",
            }
        )
        self.assertTrue(review["gate_passed"])
        self.assertFalse(review["keep_for_science_tool_qa"])

        metadata_only = _normalize_science_tool_gate_review(
            {
                **review,
                "tool_reasoning_role": "optional_metadata",
                "tool_dependent_intermediate_conclusion": "The identifier maps to a compound name.",
                "bridge_to_claim": "The mapped name does not materially affect the focal claim.",
            }
        )
        self.assertFalse(metadata_only["gate_passed"])

        partial_relevance = _normalize_science_tool_gate_review(
            {
                **review,
                "claim_relevance": "partial",
            }
        )
        self.assertFalse(partial_relevance["gate_passed"])

        missing_bridge = _normalize_science_tool_gate_review(
            {
                **review,
                "bridge_to_claim": "",
            }
        )
        self.assertFalse(missing_bridge["gate_passed"])

    def test_science_tool_artifact_review_requires_plan_matched_result(self) -> None:
        science_artifact = {
            "candidates": [
                {
                    "science_results": [
                        {
                            "tool_family": "materials_chemistry",
                            "operation": "pymatgen_composition_parse",
                            "status": "ok",
                            "target": {"target_type": "material_formula", "query": "Li3PO4"},
                            "result": {"reduced_formula": "Li3PO4"},
                        }
                    ]
                }
            ]
        }
        review = _science_tool_artifact_review(
            science_artifact,
            plan_artifact={"tool_family": "spectroscopy", "tool_reasoning_role": "execution_enabling_retrieval"},
        )

        self.assertEqual(review["ok_result_count"], 1)
        self.assertEqual(review["plan_matched_ok_result_count"], 0)
        self.assertEqual(review["artifact_strength"], "none")
        self.assertFalse(review["usable_for_science_tool_qa"])

    def test_run_pipeline_science_tool_gate_rejects_table_only_candidate_before_llm(self) -> None:
        doc = sample_doc()
        label = (
            "Benchmark table reports accuracy, F1, ranking, model performance, and margin comparisons "
            "without molecular identifiers, sequence accessions, material formulas, spectra, or catalog objects."
        )
        for node in doc["nodes"]:
            if node["id"] in {"figure_ref_1", "table_ref_1", "evidence_a", "evidence_b", "claim_pref"}:
                node["label"] = label
                node["caption_text"] = label
                node["introduction"] = label
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=doc),
            patch("scimmr.construction.core.qa.pipeline._review_science_tool_candidate_with_llm") as gate_mock,
            patch("scimmr.construction.core.qa.pipeline._run_llm_for_candidate", side_effect=lambda out, *args, **kwargs: out),
        ):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="computer",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
                qa_mode="mixed_code_audit",
                science_tool_gate=True,
            )

        gate_mock.assert_not_called()
        self.assertEqual(out["science_tool_gate"]["rule_recalled_candidate_count"], 0)
        self.assertEqual(out["science_tool_gate"]["accepted_candidate_count"], 0)
        self.assertEqual(out["question_candidates"], [])

    def test_run_pipeline_science_tool_gate_reports_llm_error_separately(self) -> None:
        doc = sample_doc()
        label = (
            "Li3PO4 Raman spectra comparison table with RRUFF reference, ICSD No. 77095, Raman frequencies, "
            "Raman intensities, and peak-position matching context for the focal claim."
        )
        for node in doc["nodes"]:
            if node["id"] in {"figure_ref_1", "table_ref_1", "evidence_a", "evidence_b", "claim_pref"}:
                node["label"] = label
                node["caption_text"] = label
                node["introduction"] = label
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=doc),
            patch(
                "scimmr.construction.core.qa.pipeline._review_science_tool_candidate_with_llm",
                return_value={
                    "review_status": "error",
                    "keep_for_science_tool_qa": False,
                    "science_tool_necessity": "incidental",
                    "claim_relevance": "weak",
                    "tool_input_status": "missing",
                    "expected_artifact_strength": "weak",
                    "leakage_risk": "high",
                    "tool_family": "spectroscopy",
                    "required_inputs": [],
                    "expected_operations": [],
                    "expected_tool_outputs": [],
                    "why_science_tool_needed": "",
                    "risk_flags": ["science_tool_gate_error"],
                    "reason": "Science-tool gate failed: Connection error.",
                    "gate_passed": False,
                    "error": "Connection error.",
                },
            ) as gate_mock,
            patch("scimmr.construction.core.qa.pipeline._run_llm_for_candidate", side_effect=lambda out, *args, **kwargs: out),
        ):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="physics",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
                qa_mode="mixed_code_audit",
                science_tool_gate=True,
            )

        gate_mock.assert_called_once()
        self.assertEqual(out["science_tool_gate"]["rule_recalled_candidate_count"], 1)
        self.assertEqual(out["science_tool_gate"]["accepted_candidate_count"], 0)
        self.assertEqual(out["science_tool_gate"]["error_candidate_count"], 1)
        self.assertEqual(out["science_tool_gate"]["rejected_candidate_count"], 0)
        self.assertEqual(out["science_tool_gate"]["reviews"][0]["review_status"], "error")
        self.assertEqual(out["science_tool_gate"]["reviews"][0]["review"]["review_status"], "error")
        self.assertEqual(out["question_candidates"], [])

    def test_science_tool_signal_uses_selected_reference_source_text(self) -> None:
        doc = sample_doc()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            article_dir = root / "paper"
            media_dir = article_dir / "manual_reference_candidates" / "media"
            media_dir.mkdir(parents=True)
            (article_dir / "manual_reference_candidates" / "manual_reference_candidates.json").write_text(
                json.dumps(
                    [
                        {
                            "candidate_id": "manual_cand_001",
                            "citation_hint": "Table 5",
                            "caption_text": "Top potential CYP inhibitor drugs",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            (article_dir / "content_list_v2.json").write_text(
                json.dumps(
                    {
                        "blocks": [
                            {
                                "type": "table",
                                "caption": "Table 5 Top potential CYP inhibitor drugs",
                                "html": (
                                    "<table><tr><td>CHEMBL ID</td><td>Drug name</td></tr>"
                                    "<tr><td>CHEMBL501849</td><td>Simeprevir</td></tr></table>"
                                ),
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            for node in doc["nodes"]:
                if node["id"] == "table_ref_1":
                    node["media_path"] = str(media_dir / "manual_cand_001.png")
                    node["caption_text"] = "Top potential CYP inhibitor drugs"
                    node["label"] = "Table 5 ranked top inhibitors."
            signal = _science_tool_candidate_signal(
                doc,
                set(sample_proven()),
                claim_id="claim_pref",
                reference_ids=("table_ref_1",),
            )

        self.assertTrue(signal["is_science_tool_candidate"])
        self.assertIn("chembl_id", signal["target_types"])
        self.assertIn("chembl_id_column", signal["schema_cue_hits"])
        self.assertTrue(signal["paper_local_source_text_used"])
        self.assertEqual(signal["signal_tier"], "executable_strong")

    def test_science_tool_gate_payload_adds_localized_focus_context(self) -> None:
        doc = sample_doc()
        label = (
            "Li3PO4 Raman spectrum with RRUFF reference peaks near 950 cm-1 and ICSD 77095; "
            "the spectral agreement supports the selected materials claim."
        )
        for node in doc["nodes"]:
            if node["id"] in {"figure_ref_1", "table_ref_1", "evidence_a", "claim_mid", "claim_pref"}:
                node["label"] = label
                node["caption_text"] = label
                node["introduction"] = label

        candidate = ClaimWitnessCandidate(
            claim_id="claim_pref",
            witness_node_ids=frozenset({"figure_ref_1", "table_ref_1", "evidence_a", "claim_mid", "claim_pref"}),
            reference_ids=("figure_ref_1", "table_ref_1"),
            reference_count=2,
            dependency_depth=3,
            node_count=5,
            witness_score=(2, 1, 1, 1),
        )
        strict_signal = _code_audit_candidate_signal(doc, set(candidate.witness_node_ids))
        broad_signal = _code_audit_broad_candidate_signal(
            doc,
            set(candidate.witness_node_ids),
            strict_signal=strict_signal,
        )
        science_signal = _science_tool_candidate_signal(
            doc,
            set(candidate.witness_node_ids),
            claim_id="claim_pref",
            reference_ids=candidate.reference_ids,
        )

        payload = _science_tool_gate_payload(doc, candidate, science_signal)

        self.assertTrue(payload["science_tool_focus"]["executable_targets"])
        self.assertTrue(payload["science_tool_focus"]["tool_linked_reference_snippets"])
        self.assertTrue(payload["science_tool_focus"]["tool_linked_witness_nodes"])
        self.assertTrue(payload["science_tool_focus"]["claim_chain_nodes"])
        self.assertIn("Li3PO4", " ".join(payload["science_tool_focus"]["focus_terms"]))
        self.assertEqual(payload["strict_code_signal"], strict_signal)
        self.assertEqual(payload["broad_code_signal"], broad_signal)

    def test_science_tool_signal_schema_only_does_not_recall_candidate(self) -> None:
        doc = sample_doc()
        label = "Table columns: UniProt accession, GEO accession, probability score, rank."
        for node in doc["nodes"]:
            if node["id"] in {"figure_ref_1", "table_ref_1", "evidence_a", "evidence_b", "claim_pref"}:
                node["label"] = label
                node["caption_text"] = label
                node["introduction"] = label

        signal = _science_tool_candidate_signal(
            doc,
            set(sample_proven()),
            claim_id="claim_pref",
            reference_ids=("figure_ref_1", "table_ref_1"),
        )

        self.assertFalse(signal["is_science_tool_candidate"])
        self.assertEqual(signal["signal_tier"], "schema_only")
        self.assertGreaterEqual(signal["schema_only_count"], 1)

    def test_science_tool_gate_rescues_strong_candidate_from_broad_enumeration(self) -> None:
        doc = sample_doc()
        schema_label = "Table columns: UniProt accession, GEO accession, probability score, rank."
        strong_label = (
            "Li3PO4 Raman RRUFF material formula, ICSD No. 77095, peak comparison, "
            "and spectrum context needed for the focal agreement claim."
        )
        for node in doc["nodes"]:
            if node["id"] in {"figure_ref_1", "table_ref_1", "evidence_a", "evidence_b", "claim_pref"}:
                node["label"] = schema_label
                node["caption_text"] = schema_label
                node["introduction"] = schema_label
        doc["nodes"].extend(
            [
                {"id": "evidence_rescue", "type": "evidence", "label": strong_label, "caption_text": strong_label},
                {"id": "claim_rescue", "type": "claim", "label": "Rescue claim", "attributes": {"citation": None}},
            ]
        )
        main_candidate = ClaimWitnessCandidate(
            claim_id="claim_pref",
            witness_node_ids=frozenset(sample_proven()),
            reference_ids=("figure_ref_1", "table_ref_1"),
            reference_count=2,
            dependency_depth=2,
            node_count=len(sample_proven()),
            witness_score=(1, 1, 1, 1),
        )
        rescue_witness = {"figure_ref_1", "table_ref_1", "basis_common", "evidence_rescue", "claim_rescue"}
        rescue_candidate = ClaimWitnessCandidate(
            claim_id="claim_rescue",
            witness_node_ids=frozenset(rescue_witness),
            reference_ids=("figure_ref_1", "table_ref_1"),
            reference_count=2,
            dependency_depth=3,
            node_count=len(rescue_witness),
            witness_score=(2, 1, 1, 1),
        )
        passing_review = {
            "keep_for_science_tool_qa": True,
            "science_tool_necessity": "useful",
            "claim_relevance": "direct",
            "tool_reasoning_role": "essential_intermediate",
            "subgraph_integration": "connected",
            "tool_input_status": "paper_local",
            "expected_artifact_strength": "medium",
            "leakage_risk": "low",
            "tool_family": "spectroscopy",
            "required_inputs": ["Li3PO4 formula and Raman context"],
            "expected_operations": ["compare peak evidence"],
            "expected_tool_outputs": ["frozen peak summary"],
            "tool_dependent_intermediate_conclusion": "The Raman evidence is chemically tied to the selected claim.",
            "bridge_to_claim": "That tied Raman sub-evidence supports the focal multi-reference claim.",
            "why_science_tool_needed": "The frozen peak summary is needed before QA generation.",
            "risk_flags": [],
            "reason": "The science-tool step is central to the rescue candidate.",
        }

        with (
            patch(
                "scimmr.construction.core.qa.pipeline.select_diverse_claim_witness_candidates",
                return_value=[main_candidate],
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.enumerate_claim_witness_candidates",
                return_value=[main_candidate, rescue_candidate],
            ),
            patch(
                "scimmr.construction.core.qa.pipeline._review_science_tool_candidate_with_llm",
                return_value=passing_review,
            ),
        ):
            selected, _, gate_trace, gate_meta = _select_mixed_candidates_with_science_tool_gate(
                doc,
                ref_count_min=2,
                ref_count_max=5,
                max_gate_candidates=4,
                max_output_candidates=4,
                model=None,
            )

        self.assertEqual([candidate.claim_id for candidate in selected], ["claim_rescue"])
        self.assertEqual(gate_trace[0]["candidate_source"], "broad_enumeration_rescue")
        self.assertEqual(gate_meta["augmented_candidate_review_count"], 1)
        self.assertGreaterEqual(gate_meta["schema_only_filtered_candidate_count"], 1)

    def test_run_pipeline_code_audit_rejects_non_code_solvable_materials(self) -> None:
        doc = sample_doc()
        replacement_labels = {
            "figure_ref_1": "Microscopy panel showing cell morphology.",
            "table_ref_1": "Descriptive sample inventory table.",
            "evidence_a": "Cells show a rounded morphology in the image.",
            "evidence_b": "The table lists sample annotations without a quantitative comparison.",
            "claim_mid": "The observed cells have a distinct morphology.",
            "claim_pref": "The figure and table describe the same qualitative sample context.",
        }
        for node in doc["nodes"]:
            label = replacement_labels.get(str(node.get("id") or ""))
            if label is None:
                continue
            node["label"] = label
            node["caption_text"] = label
            node["introduction"] = label
            attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
            attrs["detail"] = label
            node["attributes"] = attrs

        with patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=doc):
            with self.assertRaisesRegex(ValueError, "requires a candidate subgraph"):
                run_pipeline(
                    Path("argument_graph.json"),
                    discipline="chemistry",
                    figure_ids=["figure_ref_1", "table_ref_1"],
                    n_figures=(2, 5),
                    skip_llm=True,
                    qa_mode="code_audit",
                )

    def test_run_pipeline_relabels_references_before_qa_artifact(self) -> None:
        with patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=sample_doc()):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="computer",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
                skip_llm=True,
            )

        self.assertEqual(len(out["question_candidates"]), 1)
        self.assertEqual(out["question_candidates"][0]["selected_reference_ids"], ["image_1", "table_1"])
        candidate = out["question_candidates"][0]
        self.assertEqual(candidate["candidate_id"], "candidate_01")
        node_by_id = {node["id"]: node for node in candidate["subgraph"]["nodes"]}
        self.assertIn("image_1", node_by_id)
        self.assertIn("table_1", node_by_id)
        self.assertNotIn("figure_ref_1", node_by_id)
        self.assertNotIn("table_ref_1", node_by_id)
        self.assertEqual(node_by_id["image_1"]["attributes"]["citation"], "Figure 1")
        self.assertEqual(node_by_id["table_1"]["attributes"]["citation"], "Table 1")
        self.assertIn({"source": "evidence_a", "target": "image_1", "type": "proven_by"}, candidate["subgraph"]["edges"])
        self.assertIn({"source": "evidence_b", "target": "table_1", "type": "proven_by"}, candidate["subgraph"]["edges"])
        steps = candidate["gold_derivation"]["preferred_claim_execution_plan"]["steps"]
        self.assertEqual(steps[0]["source_reference_ids"], ["image_1"])
        self.assertEqual(steps[2]["source_reference_ids"], ["table_1"])
        serialized = json.dumps(out, ensure_ascii=False)
        self.assertNotIn("figure_ref_1", serialized)
        self.assertNotIn("table_ref_1", serialized)

    def test_run_pipeline_relabels_extended_data_table_citation_in_qa_artifact(self) -> None:
        doc = sample_doc()
        for node in doc["nodes"]:
            if node["id"] == "table_ref_1":
                attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
                attrs["citation"] = "Extended Data Table 2"
                node["attributes"] = attrs
                node["caption_text"] = "Extended Data Table 2. Background components."
                node["citation_hint"] = "Extended Data Table 2"
                break

        with patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=doc):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="computer",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
                skip_llm=True,
            )

        node_by_id = {node["id"]: node for node in out["question_candidates"][0]["subgraph"]["nodes"]}
        self.assertEqual(node_by_id["table_1"]["attributes"]["citation"], "Table 1")

    def test_run_pipeline_passes_qa_local_references_to_llm(self) -> None:
        gold_derivation = sample_gold_derivation()
        gold_derivation["qa_eligible_claim_ids"] = ["claim_mid", "claim_pref"]
        captured: dict[str, object] = {}

        def _planner_side_effect(doc: dict, gold: dict, ids: list[str], **kwargs: object) -> dict:
            captured["doc"] = doc
            captured["gold"] = gold
            captured["ids"] = ids
            return {
                "preferred_claim_id": "claim_pref",
                "preferred_claim_label": "Preferred claim",
                "evidence_dialogues": [],
                "transition_bridges": [],
            }

        question_payload = {
            "question": "Across Figure 1 and Table 1, what local pattern constrains the method comparison?",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=sample_doc()),
            patch("scimmr.construction.core.qa.pipeline.compute_proven_conjunction", return_value=sample_proven()),
            patch("scimmr.construction.core.qa.pipeline.best_focal_claim_and_witness", return_value=("claim_pref", sample_proven())),
            patch("scimmr.construction.core.qa.pipeline.build_gold_derivation", return_value=gold_derivation),
            patch("scimmr.construction.core.qa.pipeline.generate_question_planner_with_llm", side_effect=_planner_side_effect),
            patch("scimmr.construction.core.qa.pipeline.generate_question_with_llm", return_value=question_payload),
            patch("scimmr.construction.core.qa.pipeline.evaluate_question_rubric_with_llm", return_value=rubric(
                anchor_quality=3,
                reasoning_quality=3,
                target_specificity=3,
                stem_naturalness=3,
                leakage_quality=3,
                rewrite_recommended=False,
            )),
            patch("scimmr.construction.core.qa.pipeline.generate_standard_answer_with_llm", return_value={
                "answer": "Preferred claim.",
                "reasoning_outline": "",
                "involved_reference_ids": ["image_1", "table_1"],
                "trajectory_steps": [],
            }),
        ):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="computer",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
            )

        self.assertEqual(captured["ids"], ["image_1", "table_1"])
        captured_doc = captured["doc"]
        self.assertIsInstance(captured_doc, dict)
        captured_gold = captured["gold"]
        self.assertIsInstance(captured_gold, dict)
        serialized_prompt_inputs = json.dumps(
            {"doc": captured_doc, "gold": captured_gold, "ids": captured["ids"]},
            ensure_ascii=False,
        )
        self.assertNotIn("figure_ref_1", serialized_prompt_inputs)
        self.assertNotIn("table_ref_1", serialized_prompt_inputs)
        self.assertIn("image_1", serialized_prompt_inputs)
        self.assertIn("table_1", serialized_prompt_inputs)
        self.assertEqual(out["question_candidates"][0]["llm_question"]["involved_reference_ids"], ["image_1", "table_1"])

    def test_run_pipeline_does_not_trigger_rewrite_for_compression_only_even_above_threshold(self) -> None:
        planner_payload = {
            "preferred_claim_id": "claim_pref",
            "preferred_claim_label": "Preferred claim",
            "evidence_dialogues": [],
            "transition_bridges": [],
        }
        original_question_payload = {
            "question": "Across Figure 1 and Table 1, how does the perturbation-dependent cellular-state transition, benchmark-linked response pattern, and downstream readout relationship fit together in the evaluated system?",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        initial_rubric = rubric(
            anchor_quality=3,
            reasoning_quality=3,
            target_specificity=3,
            stem_naturalness=3,
            leakage_quality=3,
            rewrite_recommended=False,
            summary="Passes threshold but still sounds compressed.",
        )
        initial_rubric["issues"] = [
            {
                "dimension": "stem_naturalness",
                "severity": "medium",
                "reason": "The stem is readable but uses compressed phrasing and high information density in one sentence.",
                "fix": "Reduce information stacking and split the sentence if needed for readability.",
            }
        ]
        standard_payload = {
            "answer": "Preferred claim.",
            "reasoning_outline": "Use the original question.",
            "involved_reference_ids": ["image_1", "table_1"],
            "trajectory_steps": [],
        }
        gold_derivation = sample_gold_derivation()
        gold_derivation["qa_eligible_claim_ids"] = ["claim_mid", "claim_pref"]
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=sample_doc()),
            patch("scimmr.construction.core.qa.pipeline.compute_proven_conjunction", return_value=sample_proven()),
            patch(
                "scimmr.construction.core.qa.pipeline.best_focal_claim_and_witness",
                return_value=("claim_pref", sample_proven()),
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.subgraph_from_node_set",
                return_value={"nodes": [], "edges": [], "subgraph_meta": {}},
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.build_gold_derivation",
                return_value=gold_derivation,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.generate_question_planner_with_llm",
                return_value=planner_payload,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.generate_question_with_llm",
                return_value=original_question_payload,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.evaluate_question_rubric_with_llm",
                return_value=initial_rubric,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.rewrite_question_with_llm",
            ) as rewrite_mock,
            patch(
                "scimmr.construction.core.qa.pipeline.generate_standard_answer_with_llm",
                return_value=standard_payload,
            ),
        ):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="computer",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
            )

        candidate = out["question_candidates"][0]
        self.assertFalse(rewrite_mock.called)
        self.assertFalse(candidate["question_rewrite_trace"]["rewrite_triggered"])
        self.assertFalse(candidate["question_rewrite_trace"]["rewrite_trigger_reasons"]["overall_score_below_threshold"])
        self.assertEqual(candidate["llm_question"]["question"], original_question_payload["question"])

    def test_run_pipeline_does_not_trigger_rewrite_for_compression_only_from_computer_notes(self) -> None:
        planner_payload = {
            "preferred_claim_id": "claim_pref",
            "preferred_claim_label": "Preferred claim",
            "evidence_dialogues": [],
            "transition_bridges": [],
        }
        original_question_payload = {
            "question": "Across Figure 1 and Table 1, what explanation follows from the reported behavior?",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        initial_rubric = rubric(
            anchor_quality=3,
            reasoning_quality=3,
            target_specificity=3,
            stem_naturalness=3,
            leakage_quality=3,
            rewrite_recommended=False,
            summary="Passes threshold but still sounds compressed to the computer rubric.",
        )
        initial_rubric["issues"] = [
            {
                "dimension": "stem_naturalness",
                "severity": "medium",
                "reason": "The question still feels overly compressed and relies on information stacking.",
                "fix": "Keep the wording more natural and reduce information stacking.",
            }
        ]
        standard_payload = {
            "answer": "Preferred claim.",
            "reasoning_outline": "Use the original question.",
            "involved_reference_ids": ["image_1", "table_1"],
            "trajectory_steps": [],
        }
        gold_derivation = sample_gold_derivation()
        gold_derivation["qa_eligible_claim_ids"] = ["claim_mid", "claim_pref"]
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=sample_doc()),
            patch("scimmr.construction.core.qa.pipeline.compute_proven_conjunction", return_value=sample_proven()),
            patch(
                "scimmr.construction.core.qa.pipeline.best_focal_claim_and_witness",
                return_value=("claim_pref", sample_proven()),
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.subgraph_from_node_set",
                return_value={"nodes": [], "edges": [], "subgraph_meta": {}},
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.build_gold_derivation",
                return_value=gold_derivation,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.generate_question_planner_with_llm",
                return_value=planner_payload,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.generate_question_with_llm",
                return_value=original_question_payload,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.evaluate_question_rubric_with_llm",
                return_value=initial_rubric,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.rewrite_question_with_llm",
            ) as rewrite_mock,
            patch(
                "scimmr.construction.core.qa.pipeline.generate_standard_answer_with_llm",
                return_value=standard_payload,
            ),
        ):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="computer",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
            )

        candidate = out["question_candidates"][0]
        self.assertFalse(rewrite_mock.called)
        self.assertFalse(candidate["question_rewrite_trace"]["rewrite_triggered"])
        self.assertEqual(candidate["llm_question"]["question"], original_question_payload["question"])

    def test_run_pipeline_rejects_mismatched_graph_discipline(self) -> None:
        doc = sample_doc()
        doc["discipline"] = "biology"
        with patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=doc):
            with self.assertRaisesRegex(ValueError, "does not match graph discipline"):
                run_pipeline(
                    Path("argument_graph.json"),
                    discipline="computer",
                    figure_ids=["figure_ref_1", "table_ref_1"],
                    n_figures=(2, 5),
                )

    def test_run_pipeline_records_question_rewrite_trace(self) -> None:
        planner_payload = {
            "preferred_claim_id": "claim_pref",
            "preferred_claim_label": "Preferred claim",
            "evidence_dialogues": [
                {
                    "step": 1,
                    "derived_node_id": "evidence_a",
                    "derived_statement": "Observation A",
                    "source_reference_ids": ["image_1"],
                    "source_basis_ids": [],
                    "key_region": [0.0, 0.0, 1.0, 1.0],
                    "sample_count": 1,
                    "samples": [{"sample_index": 1, "observation_question": "What should be checked in Figure 1?"}],
                },
                {
                    "step": 2,
                    "derived_node_id": "evidence_b",
                    "derived_statement": "Observation B",
                    "source_reference_ids": ["table_1"],
                    "source_basis_ids": [],
                    "key_region": [0.0, 0.0, 1.0, 1.0],
                    "sample_count": 1,
                    "samples": [{"sample_index": 1, "observation_question": "What should be checked in Table 1?"}],
                },
            ],
            "transition_bridges": [
                {
                    "step": 3,
                    "derived_node_id": "claim_mid",
                    "bridge_question": "Given those observations, what conclusion is supported?",
                    "support_status": "sufficient",
                    "support_gap_rationale": "The observations are treated as enough for the local bridge.",
                    "missing_knowledge_units": [],
                    "covered_basis_ids": [],
                }
            ],
        }
        original_question_payload = {
            "question": "Across Figure 1, Figure 2, Table 1, and Table 2, what should be observed in each material? What does each observation support? What overall conclusion follows?",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        rewritten_question_payload = {
            "question": "Taking Figure 1 and Table 1 together, what broader explanation is best supported, and what interpretation must the training evidence establish first?",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        initial_rubric = rubric(
            anchor_quality=2,
            reasoning_quality=1,
            target_specificity=1,
            stem_naturalness=1,
            leakage_quality=3,
            rewrite_recommended=True,
            summary="Rewrite recommended.",
        )
        rewritten_rubric = rubric(
            anchor_quality=3,
            reasoning_quality=3,
            target_specificity=3,
            stem_naturalness=3,
            leakage_quality=2,
            rewrite_recommended=False,
            summary="Rewrite accepted.",
        )
        standard_payload = {
            "answer": "Preferred claim.",
            "reasoning_outline": "Observation A and Observation B support the preferred claim.",
            "involved_reference_ids": ["image_1", "table_1"],
            "trajectory_steps": [],
        }
        gold_derivation = sample_gold_derivation()
        gold_derivation["qa_eligible_claim_ids"] = ["claim_mid", "claim_pref"]
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=sample_doc()),
            patch("scimmr.construction.core.qa.pipeline.compute_proven_conjunction", return_value=sample_proven()),
            patch(
                "scimmr.construction.core.qa.pipeline.best_focal_claim_and_witness",
                return_value=("claim_pref", sample_proven()),
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.subgraph_from_node_set",
                return_value={"nodes": [], "edges": [], "subgraph_meta": {}},
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.build_gold_derivation",
                return_value=gold_derivation,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.generate_question_planner_with_llm",
                return_value=planner_payload,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.generate_question_with_llm",
                return_value=original_question_payload,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.evaluate_question_rubric_with_llm",
                side_effect=[initial_rubric, rewritten_rubric],
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.rewrite_question_with_llm",
                return_value=rewritten_question_payload,
            ) as rewrite_mock,
            patch(
                "scimmr.construction.core.qa.pipeline.generate_standard_answer_with_llm",
                return_value=standard_payload,
            ) as standard_mock,
        ):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="computer",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
            )

        candidate = out["question_candidates"][0]
        self.assertTrue(rewrite_mock.called)
        self.assertEqual(
            standard_mock.call_args.args[3]["question"],
            rewritten_question_payload["question"],
        )
        self.assertEqual(candidate["llm_question"]["question"], rewritten_question_payload["question"])
        self.assertGreaterEqual(candidate["question_llm_rubric"]["overall_score"], QUESTION_RUBRIC_PASSING_SCORE)
        self.assertTrue(candidate["question_rewrite_trace"]["rewrite_triggered"])
        self.assertTrue(candidate["question_rewrite_trace"]["rewrite_attempted"])
        self.assertTrue(candidate["question_rewrite_trace"]["rewrite_accepted"])
        self.assertEqual(candidate["question_rewrite_trace"]["rewrite_attempt_count"], 1)
        self.assertEqual(candidate["question_rewrite_trace"]["rewrite_stop_reason"], "target_reached")
        self.assertEqual(
            candidate["question_rewrite_trace"]["original_question_payload"]["question"],
            original_question_payload["question"],
        )
        self.assertEqual(
            candidate["question_rewrite_trace"]["original_question_llm_rubric"]["overall_score"],
            initial_rubric["overall_score"],
        )
        self.assertEqual(
            candidate["question_rewrite_trace"]["final_question_payload"]["question"],
            rewritten_question_payload["question"],
        )
        self.assertGreaterEqual(
            candidate["question_rewrite_trace"]["final_question_llm_rubric"]["overall_score"],
            QUESTION_RUBRIC_PASSING_SCORE,
        )
        self.assertEqual(len(candidate["question_rewrite_trace"]["rewrite_attempts"]), 1)
        self.assertNotIn("feedback", candidate["question_rewrite_trace"])
        self.assertNotIn("selected_figure_ids", out)
        self.assertNotIn("llm_qa", out)
        self.assertEqual(candidate["llm_token_usage"]["call_count"], 0)
        self.assertEqual(candidate["llm_token_usage"]["total"]["total_tokens"], 0)

    def test_run_pipeline_rewrites_until_target_score_reached(self) -> None:
        planner_payload = {
            "preferred_claim_id": "claim_pref",
            "preferred_claim_label": "Preferred claim",
            "evidence_dialogues": [],
            "transition_bridges": [],
        }
        original_question_payload = {
            "question": "Across Figure 1 and Table 1, what explanation follows?",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        rewritten_question_payload_round_1 = {
            "question": "Across Figure 1 and Table 1, what broader explanation is suggested by the observed patterns?",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        rewritten_question_payload_round_2 = {
            "question": "Taking Figure 1 and Table 1 together, what local interpretation must be established before the broader explanation is justified?",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        initial_rubric = rubric(
            anchor_quality=2,
            reasoning_quality=1,
            target_specificity=1,
            stem_naturalness=1,
            leakage_quality=3,
            rewrite_recommended=True,
            summary="Rewrite recommended.",
        )
        rewritten_rubric_round_1 = rubric(
            anchor_quality=2,
            reasoning_quality=1,
            target_specificity=1,
            stem_naturalness=1,
            leakage_quality=3,
            rewrite_recommended=True,
            summary="Still needs rewrite.",
        )
        rewritten_rubric_round_2 = rubric(
            anchor_quality=3,
            reasoning_quality=3,
            target_specificity=3,
            stem_naturalness=3,
            leakage_quality=2,
            rewrite_recommended=False,
            summary="Qualified.",
        )
        standard_payload = {
            "answer": "Preferred claim.",
            "reasoning_outline": "Use the rewritten question.",
            "involved_reference_ids": ["image_1", "table_1"],
            "trajectory_steps": [],
        }
        gold_derivation = sample_gold_derivation()
        gold_derivation["qa_eligible_claim_ids"] = ["claim_mid", "claim_pref"]
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=sample_doc()),
            patch("scimmr.construction.core.qa.pipeline.compute_proven_conjunction", return_value=sample_proven()),
            patch(
                "scimmr.construction.core.qa.pipeline.best_focal_claim_and_witness",
                return_value=("claim_pref", sample_proven()),
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.subgraph_from_node_set",
                return_value={"nodes": [], "edges": [], "subgraph_meta": {}},
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.build_gold_derivation",
                return_value=gold_derivation,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.generate_question_planner_with_llm",
                return_value=planner_payload,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.generate_question_with_llm",
                return_value=original_question_payload,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.evaluate_question_rubric_with_llm",
                side_effect=[initial_rubric, rewritten_rubric_round_1, rewritten_rubric_round_2],
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.rewrite_question_with_llm",
                side_effect=[rewritten_question_payload_round_1, rewritten_question_payload_round_2],
            ) as rewrite_mock,
            patch(
                "scimmr.construction.core.qa.pipeline.generate_standard_answer_with_llm",
                return_value=standard_payload,
            ) as standard_mock,
        ):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="computer",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
            )

        candidate = out["question_candidates"][0]
        self.assertEqual(rewrite_mock.call_count, 2)
        self.assertEqual(
            standard_mock.call_args.args[3]["question"],
            rewritten_question_payload_round_2["question"],
        )
        self.assertEqual(candidate["llm_question"]["question"], rewritten_question_payload_round_2["question"])
        self.assertGreaterEqual(candidate["question_llm_rubric"]["overall_score"], QUESTION_RUBRIC_PASSING_SCORE)
        self.assertEqual(candidate["question_rewrite_trace"]["rewrite_attempt_count"], 2)
        self.assertEqual(candidate["question_rewrite_trace"]["rewrite_stop_reason"], "target_reached")
        self.assertEqual(len(candidate["question_rewrite_trace"]["rewrite_attempts"]), 2)
        self.assertTrue(candidate["question_rewrite_trace"]["rewrite_attempts"][0]["accepted"])
        self.assertEqual(
            candidate["question_rewrite_trace"]["rewrite_attempts"][0]["accept_reason"],
            "score_tied_nonworse",
        )
        self.assertEqual(
            candidate["question_rewrite_trace"]["rewrite_attempts"][0]["candidate_score"],
            rewritten_rubric_round_1["overall_score"],
        )
        self.assertTrue(candidate["question_rewrite_trace"]["rewrite_attempts"][1]["accepted"])
        self.assertEqual(
            candidate["question_rewrite_trace"]["rewrite_attempts"][1]["accept_reason"],
            "score_improved",
        )
        self.assertEqual(
            rewrite_mock.call_args_list[1].args[4]["question"],
            rewritten_question_payload_round_1["question"],
        )
        self.assertEqual(len(rewrite_mock.call_args_list[1].args[6]), 1)

    def test_run_pipeline_stops_after_two_unaccepted_rewrite_attempts(self) -> None:
        planner_payload = {
            "preferred_claim_id": "claim_pref",
            "preferred_claim_label": "Preferred claim",
            "evidence_dialogues": [],
            "transition_bridges": [],
        }
        original_question_payload = {
            "question": "Across Figure 1 and Table 1, what explanation follows?",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        unchanged_candidate_payload = dict(original_question_payload)
        regressed_candidate_payload = {
            "question": "Across Figure 1 and Table 1, what broad takeaway emerges?",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        initial_rubric = rubric(
            anchor_quality=2,
            reasoning_quality=1,
            target_specificity=1,
            stem_naturalness=1,
            leakage_quality=3,
            rewrite_recommended=True,
            summary="Rewrite recommended.",
        )
        regressed_rubric = rubric(
            anchor_quality=1,
            reasoning_quality=1,
            target_specificity=1,
            stem_naturalness=1,
            leakage_quality=3,
            rewrite_recommended=True,
            summary="Still weak.",
        )
        standard_payload = {
            "answer": "Preferred claim.",
            "reasoning_outline": "Use the best available question.",
            "involved_reference_ids": ["image_1", "table_1"],
            "trajectory_steps": [],
        }
        gold_derivation = sample_gold_derivation()
        gold_derivation["qa_eligible_claim_ids"] = ["claim_mid", "claim_pref"]
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=sample_doc()),
            patch("scimmr.construction.core.qa.pipeline.compute_proven_conjunction", return_value=sample_proven()),
            patch(
                "scimmr.construction.core.qa.pipeline.best_focal_claim_and_witness",
                return_value=("claim_pref", sample_proven()),
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.subgraph_from_node_set",
                return_value={"nodes": [], "edges": [], "subgraph_meta": {}},
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.build_gold_derivation",
                return_value=gold_derivation,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.generate_question_planner_with_llm",
                return_value=planner_payload,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.generate_question_with_llm",
                return_value=original_question_payload,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.evaluate_question_rubric_with_llm",
                side_effect=[initial_rubric, initial_rubric, regressed_rubric],
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.rewrite_question_with_llm",
                side_effect=[unchanged_candidate_payload, regressed_candidate_payload],
            ) as rewrite_mock,
            patch(
                "scimmr.construction.core.qa.pipeline.generate_standard_answer_with_llm",
                return_value=standard_payload,
            ) as standard_mock,
        ):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="computer",
                figure_ids=["figure_ref_1", "table_ref_1"],
                n_figures=(2, 5),
            )

        candidate = out["question_candidates"][0]
        self.assertEqual(rewrite_mock.call_count, 2)
        self.assertEqual(
            standard_mock.call_args.args[3]["question"],
            original_question_payload["question"],
        )
        self.assertEqual(candidate["llm_question"]["question"], original_question_payload["question"])
        self.assertEqual(candidate["question_llm_rubric"]["overall_score"], initial_rubric["overall_score"])
        self.assertEqual(candidate["question_rewrite_trace"]["rewrite_attempt_count"], 2)
        self.assertEqual(candidate["question_rewrite_trace"]["rewrite_stop_reason"], "stalled")
        self.assertFalse(candidate["question_rewrite_trace"]["rewrite_accepted"])
        self.assertEqual(len(candidate["question_rewrite_trace"]["rewrite_attempts"]), 2)
        self.assertEqual(
            candidate["question_rewrite_trace"]["rewrite_attempts"][0]["accept_reason"],
            "rewrite_no_change",
        )
        self.assertFalse(candidate["question_rewrite_trace"]["rewrite_attempts"][0]["accepted"])
        self.assertEqual(
            candidate["question_rewrite_trace"]["rewrite_attempts"][1]["accept_reason"],
            "score_regressed",
        )
        self.assertFalse(candidate["question_rewrite_trace"]["rewrite_attempts"][1]["accepted"])

    def test_run_pipeline_rewrites_when_hard_check_high_risk_even_if_llm_says_no(self) -> None:
        planner_payload = {
            "preferred_claim_id": "claim_pref",
            "preferred_claim_label": "Preferred claim",
            "evidence_dialogues": [],
            "transition_bridges": [],
        }
        original_question_payload = {
            "question": "How fully is the claim that method X improves accuracy supported by Figure 1 and Table 1?",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        rewritten_question_payload = {
            **original_question_payload,
            "question": "Across Figure 1 and Table 1, what local pattern best constrains the comparison of method behavior?",
        }
        initial_rubric = rubric(
            anchor_quality=3,
            reasoning_quality=3,
            target_specificity=2,
            stem_naturalness=2,
            leakage_quality=2,
            rewrite_recommended=False,
        )
        rewritten_rubric = rubric(
            anchor_quality=3,
            reasoning_quality=3,
            target_specificity=3,
            stem_naturalness=2,
            leakage_quality=3,
            rewrite_recommended=False,
        )
        standard_payload = {"answer": "Preferred claim.", "reasoning_outline": "", "involved_reference_ids": [], "trajectory_steps": []}
        gold_derivation = sample_gold_derivation()
        gold_derivation["qa_eligible_claim_ids"] = ["claim_pref"]
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=sample_doc()),
            patch("scimmr.construction.core.qa.pipeline.compute_proven_conjunction", return_value=sample_proven()),
            patch("scimmr.construction.core.qa.pipeline.best_focal_claim_and_witness", return_value=("claim_pref", sample_proven())),
            patch("scimmr.construction.core.qa.pipeline.subgraph_from_node_set", return_value={"nodes": [], "edges": [], "subgraph_meta": {}}),
            patch("scimmr.construction.core.qa.pipeline.build_gold_derivation", return_value=gold_derivation),
            patch("scimmr.construction.core.qa.pipeline.generate_question_planner_with_llm", return_value=planner_payload),
            patch("scimmr.construction.core.qa.pipeline.generate_question_with_llm", return_value=original_question_payload),
            patch("scimmr.construction.core.qa.pipeline.evaluate_question_rubric_with_llm", return_value=rewritten_rubric),
            patch("scimmr.construction.core.qa.pipeline.rewrite_question_with_llm", return_value=rewritten_question_payload) as rewrite_mock,
            patch("scimmr.construction.core.qa.pipeline.generate_standard_answer_with_llm", return_value=standard_payload),
        ):
            out = run_pipeline(Path("argument_graph.json"), discipline="computer", figure_ids=["figure_ref_1", "table_ref_1"], n_figures=(2, 5))

        self.assertTrue(rewrite_mock.called)
        candidate = out["question_candidates"][0]
        self.assertTrue(candidate["question_rewrite_trace"]["rewrite_trigger_reasons"]["hard_check_has_high_risk"])
        self.assertIn("exam_essay_style", candidate["question_rewrite_trace"]["original_question_llm_rubric"]["hard_check_failed_ids"])

    def test_run_pipeline_skips_initial_llm_rubric_for_high_risk_hard_check(self) -> None:
        planner_payload = {
            "preferred_claim_id": "claim_pref",
            "preferred_claim_label": "Preferred claim",
            "evidence_dialogues": [],
            "transition_bridges": [],
        }
        original_question_payload = {
            "question": "How fully is the claim that Figure 1 and Table 1 prove the method advantage?",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        rewritten_question_payload = {
            "question": "Across Figure 1 and Table 1, what local pattern constrains the method comparison?",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": original_question_payload["response_requirements"],
        }
        rewritten_rubric = rubric(
            anchor_quality=3,
            reasoning_quality=3,
            target_specificity=3,
            stem_naturalness=3,
            leakage_quality=3,
            rewrite_recommended=False,
        )
        standard_payload = {"answer": "Preferred claim.", "reasoning_outline": "", "involved_reference_ids": [], "trajectory_steps": []}
        gold_derivation = sample_gold_derivation()
        gold_derivation["qa_eligible_claim_ids"] = ["claim_pref"]
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=sample_doc()),
            patch("scimmr.construction.core.qa.pipeline.compute_proven_conjunction", return_value=sample_proven()),
            patch("scimmr.construction.core.qa.pipeline.best_focal_claim_and_witness", return_value=("claim_pref", sample_proven())),
            patch("scimmr.construction.core.qa.pipeline.subgraph_from_node_set", return_value={"nodes": [], "edges": [], "subgraph_meta": {}}),
            patch("scimmr.construction.core.qa.pipeline.build_gold_derivation", return_value=gold_derivation),
            patch("scimmr.construction.core.qa.pipeline.generate_question_planner_with_llm", return_value=planner_payload),
            patch("scimmr.construction.core.qa.pipeline.generate_question_with_llm", return_value=original_question_payload),
            patch("scimmr.construction.core.qa.pipeline.evaluate_question_rubric_with_llm", return_value=rewritten_rubric) as rubric_mock,
            patch("scimmr.construction.core.qa.pipeline.rewrite_question_with_llm", return_value=rewritten_question_payload) as rewrite_mock,
            patch("scimmr.construction.core.qa.pipeline.generate_standard_answer_with_llm", return_value=standard_payload),
        ):
            out = run_pipeline(Path("argument_graph.json"), discipline="computer", figure_ids=["figure_ref_1", "table_ref_1"], n_figures=(2, 5))

        self.assertTrue(rewrite_mock.called)
        self.assertEqual(rubric_mock.call_count, 1)
        candidate = out["question_candidates"][0]
        self.assertTrue(candidate["question_rewrite_trace"]["rewrite_trigger_reasons"]["rubric_skipped_by_hard_check"])
        self.assertTrue(candidate["question_rewrite_trace"]["original_question_llm_rubric"]["rubric_skipped_by_hard_check"])

    def test_run_pipeline_does_not_rewrite_when_score_passes_without_trigger(self) -> None:
        planner_payload = {
            "preferred_claim_id": "claim_pref",
            "preferred_claim_label": "Preferred claim",
            "evidence_dialogues": [],
            "transition_bridges": [],
        }
        original_question_payload = {
            "question": "Across Figure 1 and Table 1, what local pattern constrains the method comparison?",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        initial_rubric = rubric(
            anchor_quality=3,
            reasoning_quality=3,
            target_specificity=3,
            stem_naturalness=3,
            leakage_quality=3,
            rewrite_recommended=False,
        )
        standard_payload = {"answer": "Preferred claim.", "reasoning_outline": "", "involved_reference_ids": [], "trajectory_steps": []}
        gold_derivation = sample_gold_derivation()
        gold_derivation["qa_eligible_claim_ids"] = ["claim_pref"]
        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=sample_doc()),
            patch("scimmr.construction.core.qa.pipeline.compute_proven_conjunction", return_value=sample_proven()),
            patch("scimmr.construction.core.qa.pipeline.best_focal_claim_and_witness", return_value=("claim_pref", sample_proven())),
            patch("scimmr.construction.core.qa.pipeline.subgraph_from_node_set", return_value={"nodes": [], "edges": [], "subgraph_meta": {}}),
            patch("scimmr.construction.core.qa.pipeline.build_gold_derivation", return_value=gold_derivation),
            patch("scimmr.construction.core.qa.pipeline.generate_question_planner_with_llm", return_value=planner_payload),
            patch("scimmr.construction.core.qa.pipeline.generate_question_with_llm", return_value=original_question_payload),
            patch("scimmr.construction.core.qa.pipeline.evaluate_question_rubric_with_llm", return_value=initial_rubric),
            patch("scimmr.construction.core.qa.pipeline.rewrite_question_with_llm") as rewrite_mock,
            patch("scimmr.construction.core.qa.pipeline.generate_standard_answer_with_llm", return_value=standard_payload),
        ):
            out = run_pipeline(Path("argument_graph.json"), discipline="computer", figure_ids=["figure_ref_1", "table_ref_1"], n_figures=(2, 5))

        self.assertFalse(rewrite_mock.called)
        candidate = out["question_candidates"][0]
        self.assertFalse(candidate["question_rewrite_trace"]["rewrite_triggered"])
        self.assertEqual(candidate["question_rewrite_trace"]["rewrite_stop_reason"], "initial_target_reached")

    def test_run_pipeline_aggregates_multiple_candidates_and_selects_best(self) -> None:
        planner_payload = {
            "preferred_claim_id": "claim_pref",
            "preferred_claim_label": "Preferred claim",
            "evidence_dialogues": [],
            "transition_bridges": [],
        }
        question_payload_a = {
            "question": "Question A",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        question_payload_b = {
            "question": "Question B",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        rubric_a = rubric(
            anchor_quality=3,
            reasoning_quality=3,
            target_specificity=3,
            stem_naturalness=3,
            leakage_quality=3,
            rewrite_recommended=False,
        )
        rubric_b = rubric(
            anchor_quality=3,
            reasoning_quality=3,
            target_specificity=3,
            stem_naturalness=3,
            leakage_quality=3,
            rewrite_recommended=False,
        )
        rubric_b["overall_score"] = float(rubric_a["overall_score"]) + 5.0
        standard_a = {"answer": "Answer A", "reasoning_outline": "", "involved_reference_ids": [], "trajectory_steps": []}
        standard_b = {"answer": "Answer B", "reasoning_outline": "", "involved_reference_ids": [], "trajectory_steps": []}
        gold_derivation = sample_gold_derivation()
        gold_derivation["qa_eligible_claim_ids"] = ["claim_pref"]
        candidates = [
            {
                "claim_id": "claim_a",
                "reference_ids": ("figure_ref_1", "table_ref_1"),
                "witness_node_ids": frozenset(sample_proven()),
                "reference_count": 2,
                "dependency_depth": 2,
                "node_count": 7,
                "witness_score": (2, 1, 0, 7),
                "to_dict": lambda: {
                    "focal_claim_id": "claim_a",
                    "witness_node_ids": sorted(sample_proven()),
                    "reference_ids": ["figure_ref_1", "table_ref_1"],
                    "reference_count": 2,
                    "dependency_depth": 2,
                    "node_count": 7,
                    "witness_score_key": [2, 1, 0, 7],
                },
            },
            {
                "claim_id": "claim_b",
                "reference_ids": ("figure_ref_1", "table_ref_1"),
                "witness_node_ids": frozenset(sample_proven()),
                "reference_count": 2,
                "dependency_depth": 3,
                "node_count": 7,
                "witness_score": (3, 1, 0, 7),
                "to_dict": lambda: {
                    "focal_claim_id": "claim_b",
                    "witness_node_ids": sorted(sample_proven()),
                    "reference_ids": ["figure_ref_1", "table_ref_1"],
                    "reference_count": 2,
                    "dependency_depth": 3,
                    "node_count": 7,
                    "witness_score_key": [3, 1, 0, 7],
                },
            },
        ]

        class _Candidate:
            def __init__(self, payload: dict) -> None:
                self.claim_id = payload["claim_id"]
                self.reference_ids = payload["reference_ids"]
                self.witness_node_ids = payload["witness_node_ids"]
                self.reference_count = payload["reference_count"]
                self.dependency_depth = payload["dependency_depth"]
                self.node_count = payload["node_count"]
                self.witness_score = payload["witness_score"]
                self._payload = payload

            def to_dict(self) -> dict:
                return self._payload["to_dict"]()

        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=sample_doc()),
            patch(
                "scimmr.construction.core.qa.pipeline.select_diverse_claim_witness_candidates",
                return_value=[_Candidate(payload) for payload in candidates],
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.compute_proven_conjunction",
                return_value=sample_proven(),
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.subgraph_from_node_set",
                return_value={"nodes": [], "edges": [], "subgraph_meta": {}},
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.build_gold_derivation",
                return_value=gold_derivation,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.generate_question_planner_with_llm",
                return_value=planner_payload,
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.generate_question_with_llm",
                side_effect=[question_payload_a, question_payload_b],
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.evaluate_question_rubric_with_llm",
                side_effect=[rubric_a, rubric_b],
            ),
            patch(
                "scimmr.construction.core.qa.pipeline.generate_standard_answer_with_llm",
                side_effect=[standard_a, standard_b],
            ),
        ):
            out = run_pipeline(Path("argument_graph.json"), discipline="computer", figure_ids=None, n_figures=(2, 5))

        self.assertEqual(len(out["question_candidates"]), 2)
        self.assertEqual(out["question_candidates"][0]["candidate_id"], "candidate_01")
        self.assertEqual(out["question_candidates"][0]["llm_question"]["question"], "Question A")
        self.assertEqual(out["question_candidates"][0]["llm_standard_answer"]["answer"], "Answer A")
        self.assertIn("llm_token_usage", out["question_candidates"][0])
        self.assertEqual(out["question_candidates"][1]["candidate_id"], "candidate_02")
        self.assertEqual(out["question_candidates"][1]["llm_question"]["question"], "Question B")
        self.assertIn("llm_token_usage", out["question_candidates"][1])

    def test_run_pipeline_reuses_planner_step_cache_across_candidates(self) -> None:
        planner_payload = {
            "preferred_claim_id": "claim_pref",
            "preferred_claim_label": "Preferred claim",
            "evidence_dialogues": [],
            "transition_bridges": [],
        }
        question_payload = {
            "question": "Question",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        strong_rubric = rubric(
            anchor_quality=3,
            reasoning_quality=3,
            target_specificity=3,
            stem_naturalness=3,
            leakage_quality=3,
            rewrite_recommended=False,
        )
        standard_payload = {"answer": "Preferred claim.", "reasoning_outline": "", "involved_reference_ids": [], "trajectory_steps": []}
        gold_derivation = sample_gold_derivation()
        gold_derivation["qa_eligible_claim_ids"] = ["claim_pref"]

        class _Candidate:
            def __init__(self, claim_id: str, refs: tuple[str, ...]) -> None:
                self.claim_id = claim_id
                self.reference_ids = refs
                self.witness_node_ids = frozenset(sample_proven())
                self.reference_count = len(refs)
                self.dependency_depth = 3
                self.node_count = 7
                self.witness_score = (3, 1, 0, 7)

            def to_dict(self) -> dict:
                return {
                    "focal_claim_id": self.claim_id,
                    "witness_node_ids": sorted(sample_proven()),
                    "reference_ids": list(self.reference_ids),
                    "reference_count": len(self.reference_ids),
                    "dependency_depth": 3,
                    "node_count": 7,
                    "witness_score_key": [3, 1, 0, 7],
                }

        planner_calls: list[tuple[dict[str, object] | None, dict[str, object] | None]] = []

        def _planner_side_effect(*args: object, **kwargs: object) -> dict:
            planner_calls.append(
                (
                    kwargs.get("evidence_dialogue_cache"),
                    kwargs.get("transition_bridge_cache"),
                )
            )
            return planner_payload

        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=sample_doc()),
            patch(
                "scimmr.construction.core.qa.pipeline.select_diverse_claim_witness_candidates",
                return_value=[_Candidate("claim_a", ("figure_ref_1", "table_ref_1")), _Candidate("claim_b", ("figure_ref_1", "table_ref_1"))],
            ),
            patch("scimmr.construction.core.qa.pipeline.compute_proven_conjunction", return_value=sample_proven()),
            patch("scimmr.construction.core.qa.pipeline.subgraph_from_node_set", return_value={"nodes": [], "edges": [], "subgraph_meta": {}}),
            patch("scimmr.construction.core.qa.pipeline.build_gold_derivation", return_value=gold_derivation),
            patch("scimmr.construction.core.qa.pipeline.generate_question_planner_with_llm", side_effect=_planner_side_effect),
            patch("scimmr.construction.core.qa.pipeline.generate_question_with_llm", return_value=question_payload),
            patch("scimmr.construction.core.qa.pipeline.evaluate_question_rubric_with_llm", return_value=strong_rubric),
            patch("scimmr.construction.core.qa.pipeline.generate_standard_answer_with_llm", return_value=standard_payload),
        ):
            run_pipeline(Path("argument_graph.json"), discipline="computer", figure_ids=None, n_figures=(2, 5))

        self.assertEqual(len(planner_calls), 2)
        self.assertIs(planner_calls[0][0], planner_calls[1][0])
        self.assertIs(planner_calls[0][1], planner_calls[1][1])

    def test_run_pipeline_can_skip_standard_answer_generation(self) -> None:
        planner_payload = {
            "preferred_claim_id": "claim_pref",
            "preferred_claim_label": "Preferred claim",
            "evidence_dialogues": [],
            "transition_bridges": [],
        }
        question_payload = {
            "question": "Question",
            "involved_reference_ids": ["image_1", "table_1"],
            "response_requirements": {
                "min_intermediate_conclusions": 1,
                "require_evidence_attribution": True,
                "require_dependency_explanation": True,
                "forbid_direct_final_only": True,
            },
        }
        strong_rubric = rubric(
            anchor_quality=3,
            reasoning_quality=3,
            target_specificity=3,
            stem_naturalness=3,
            leakage_quality=3,
            rewrite_recommended=False,
        )
        gold_derivation = sample_gold_derivation()
        gold_derivation["qa_eligible_claim_ids"] = ["claim_pref"]

        with (
            patch("scimmr.construction.core.qa.pipeline.load_argument_graph", return_value=sample_doc()),
            patch(
                "scimmr.construction.core.qa.pipeline.select_diverse_claim_witness_candidates",
                return_value=[
                    ClaimWitnessCandidate(
                        claim_id="claim_pref",
                        witness_node_ids=frozenset(sample_proven()),
                        reference_ids=("figure_ref_1", "table_ref_1"),
                        reference_count=2,
                        dependency_depth=3,
                        node_count=7,
                        witness_score=(3, 1, 0, 7),
                    )
                ],
            ),
            patch("scimmr.construction.core.qa.pipeline.compute_proven_conjunction", return_value=sample_proven()),
            patch("scimmr.construction.core.qa.pipeline.subgraph_from_node_set", return_value={"nodes": [], "edges": [], "subgraph_meta": {}}),
            patch("scimmr.construction.core.qa.pipeline.build_gold_derivation", return_value=gold_derivation),
            patch("scimmr.construction.core.qa.pipeline.generate_question_planner_with_llm", return_value=planner_payload),
            patch("scimmr.construction.core.qa.pipeline.generate_question_with_llm", return_value=question_payload),
            patch("scimmr.construction.core.qa.pipeline.evaluate_question_rubric_with_llm", return_value=strong_rubric),
            patch("scimmr.construction.core.qa.pipeline.generate_standard_answer_with_llm") as standard_mock,
        ):
            out = run_pipeline(
                Path("argument_graph.json"),
                discipline="computer",
                figure_ids=None,
                n_figures=(2, 5),
                skip_standard_answer=True,
            )

        candidate = out["question_candidates"][0]
        standard_mock.assert_not_called()
        self.assertEqual(candidate["llm_question"]["question"], "Question")
        self.assertEqual(candidate["llm_standard_answer_skipped"], "skip_standard_answer")
        self.assertNotIn("llm_standard_answer", candidate)


if __name__ == "__main__":
    unittest.main()
