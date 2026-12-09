from __future__ import annotations

import unittest

from scimmr.construction.core.qa.science_tool_adapter import (
    parse_two_column_spectrum,
    run_science_tools_on_retrieval_artifact,
    summarize_spectrum_array,
)


class ScienceToolAdapterTests(unittest.TestCase):
    def test_summarizes_two_column_spectrum_with_scipy_peaks(self) -> None:
        array = parse_two_column_spectrum(
            """
            100 0
            101 1
            102 0
            200 0
            201 5
            202 0
            300 0
            301 3
            302 0
            """
        )

        summary = summarize_spectrum_array(array, prominence_fraction=0.1)

        self.assertEqual(summary["point_count"], 9)
        self.assertEqual(summary["peak_count"], 3)
        self.assertEqual(summary["peaks_preview"][0]["x"], 101.0)

    def test_runs_material_formula_adapter_without_network(self) -> None:
        artifact = {
            "artifact_type": "code_audit_retrieval_artifact",
            "source_graph": "graph.json",
            "candidates": [
                {
                    "claim_id": "claim_material",
                    "results": [
                        {
                            "target": {
                                "target_type": "material_formula",
                                "query": "Li3PO4",
                                "source_hint": "RRUFF/COD/Materials",
                                "required_for": "claim_material",
                            },
                            "status": "ok",
                            "source": "Serper",
                            "data": {"organic": []},
                        }
                    ],
                }
            ],
        }

        out = run_science_tools_on_retrieval_artifact(artifact)

        self.assertEqual(out["candidate_count"], 1)
        result = out["candidates"][0]["science_results"][0]
        self.assertEqual(result["tool_family"], "materials_chemistry")
        self.assertIn(result["status"], {"ok", "skipped"})

    def test_runs_rruff_spectrum_text_as_peak_summary(self) -> None:
        artifact = {
            "artifact_type": "code_audit_retrieval_artifact",
            "source_graph": "graph.json",
            "candidates": [
                {
                    "claim_id": "claim_spectrum",
                    "results": [
                        {
                            "target": {
                                "target_type": "rruff_raman_query",
                                "query": "SiO2 Raman RRUFF",
                                "source_hint": "RRUFF",
                                "required_for": "claim_spectrum",
                            },
                            "status": "ok",
                            "source": "rruff_spectrum_text",
                            "data": """
                            ##FILETYPE=Raman Processed
                            100, 0
                            101, 1
                            102, 0
                            200, 0
                            201, 5
                            202, 0
                            """,
                        }
                    ],
                }
            ],
        }

        out = run_science_tools_on_retrieval_artifact(artifact)

        result = out["candidates"][0]["science_results"][0]
        self.assertEqual(result["tool_family"], "spectroscopy")
        self.assertEqual(result["operation"], "scipy_peak_summary")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["result"]["peak_count"], 2)

    def test_runs_sdss_identifier_adapter_without_network(self) -> None:
        artifact = {
            "artifact_type": "code_audit_retrieval_artifact",
            "source_graph": "graph.json",
            "candidates": [
                {
                    "claim_id": "claim_astronomy",
                    "results": [
                        {
                            "target": {
                                "target_type": "sdss_object",
                                "query": "SDSS J123456+123456",
                                "source_hint": "SDSS",
                                "required_for": "claim_astronomy",
                            },
                            "status": "skipped",
                            "source": "Serper",
                            "data": {"organic": []},
                        }
                    ],
                }
            ],
        }

        out = run_science_tools_on_retrieval_artifact(artifact)

        result = out["candidates"][0]["science_results"][0]
        self.assertEqual(result["tool_family"], "astronomy")
        self.assertEqual(result["operation"], "astropy_parse_sdss_identifier")
        self.assertIn(result["status"], {"ok", "skipped"})
        if result["status"] == "ok":
            self.assertIn("ra_deg", result["result"])


if __name__ == "__main__":
    unittest.main()
