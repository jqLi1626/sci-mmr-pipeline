from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scimmr.construction.core.qa.retrieval_adapter import (
    _formula_to_rruff_ideal_formula,
    _rruff_raman_file_entries,
    build_retrieval_artifact,
    extract_retrieval_targets_from_text,
    extract_science_tool_schema_cues_from_text,
)


class RetrievalAdapterTests(unittest.TestCase):
    def test_extracts_material_and_database_targets(self) -> None:
        text = (
            "Fig. 3 compares Li3PO4 ICSD No. 77095 with RRUFF Raman spectra. "
            "The molecule has PubChem CID 2244 and protein accession P12345."
        )

        targets = extract_retrieval_targets_from_text(
            text,
            discipline="physics",
            required_for="claim_x",
            max_targets=20,
        )

        by_type = {target.target_type: target.query for target in targets}
        self.assertEqual(by_type["icsd_number"], "77095")
        self.assertEqual(by_type["pubchem_cid"], "2244")
        self.assertEqual(by_type["uniprot_accession"], "P12345")
        self.assertIn("material_formula", by_type)
        self.assertIn("rruff_raman_query", by_type)

    def test_rejects_short_ncbi_like_control_labels(self) -> None:
        text = "qRT-PCR bars compare adeL and adeG relative to NC_159 under untreated and CIP conditions."

        targets = extract_retrieval_targets_from_text(
            text,
            discipline="biology",
            required_for="claim_x",
            max_targets=20,
        )

        target_types = {target.target_type for target in targets}
        self.assertNotIn("ncbi_accession", target_types)

    def test_rejects_non_chemical_tokens_as_material_formulae(self) -> None:
        text = (
            "The Raman benchmark table mentions AIME2025, MATH500, AMC23, GSM8K, DS1, "
            "BMAL1, CYP3A4, CT35, anti-HSP70, Fig. S3F, and a prompted SMILES fragment [CH2:1]."
        )

        targets = extract_retrieval_targets_from_text(
            text,
            discipline="chemistry",
            required_for="claim_x",
            max_targets=20,
        )

        target_types = {target.target_type for target in targets}
        self.assertNotIn("material_formula", target_types)
        self.assertNotIn("rruff_raman_query", target_types)

    def test_requires_strong_context_for_material_formula(self) -> None:
        text = "The structure panel mentions Ag1Cu and compares XPS components under OCV and -1.2 V vs. RHE."

        targets = extract_retrieval_targets_from_text(
            text,
            discipline="chemistry",
            required_for="claim_x",
            max_targets=20,
        )

        target_types = {target.target_type for target in targets}
        self.assertNotIn("material_formula", target_types)
        self.assertNotIn("rruff_raman_query", target_types)

    def test_extracts_science_tool_schema_cues_from_table_text(self) -> None:
        text = (
            "Table 5 Top potential CYP2B6 inhibitor drugs. Columns: DrugBank ID, CHEMBL ID, "
            "Drug name, Probability score, Maximum Tanimoto similarity."
        )

        cues = extract_science_tool_schema_cues_from_text(text)

        self.assertIn("chembl_id_column", cues)

    def test_normalizes_formula_for_rruff_ideal_formula_search(self) -> None:
        self.assertEqual(_formula_to_rruff_ideal_formula("SiO2"), "SiO_2_")
        self.assertEqual(_formula_to_rruff_ideal_formula("Li3PO4"), "Li_3_PO_4_")
        self.assertEqual(_formula_to_rruff_ideal_formula("MgCO3"), "MgCO_3_")
        self.assertEqual(_formula_to_rruff_ideal_formula("Na2Si2O5"), "Na_2_Si_2_O_5_")

    def test_extracts_rruff_download_file_entries_from_odr_html(self) -> None:
        html = """
        <script>
        file_data[652600] = { "url": file_url + 90773, "legend": "R050125 514", "dr_id": 652600, "file_id": 90773 };
        file_data[657841] = { "url": file_url + 97413, "legend": "R050125 532", "dr_id": 657841, "file_id": 97413 };
        </script>
        """

        entries = _rruff_raman_file_entries(html)

        self.assertEqual([entry["file_id"] for entry in entries], ["90773", "97413"])
        self.assertEqual(entries[0]["legend"], "R050125 514")

    def test_build_artifact_uses_only_accepted_gate_claims_without_web(self) -> None:
        graph = {
            "article_id": "demo",
            "discipline": "physics",
            "nodes": [
                {"id": "ref_a", "type": "figure_ref", "label": "Li3PO4 ICSD No. 77095 RRUFF Raman spectrum."},
                {"id": "ev_a", "type": "evidence", "label": "Li3PO4 Raman comparison uses ICSD No. 77095."},
                {"id": "claim_keep", "type": "claim", "label": "The Raman comparison is source checked."},
                {"id": "ref_b", "type": "figure_ref", "label": "Plain schematic."},
                {"id": "ev_b", "type": "evidence", "label": "Plain visual evidence."},
                {"id": "claim_drop", "type": "claim", "label": "Plain claim."},
            ],
            "edges": [
                {"source": "ev_a", "target": "ref_a", "type": "proven_by"},
                {"source": "claim_keep", "target": "ev_a", "type": "supported_by"},
                {"source": "ev_b", "target": "ref_b", "type": "proven_by"},
                {"source": "claim_drop", "target": "ev_b", "type": "supported_by"},
            ],
        }
        gate = {
            "reviews": [
                {"claim_id": "claim_keep", "gate_passed": True},
                {"claim_id": "claim_drop", "gate_passed": False},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph_path = root / "argument_graph.json"
            gate_path = root / "gate.json"
            graph_path.write_text(json.dumps(graph), encoding="utf-8")
            gate_path.write_text(json.dumps(gate), encoding="utf-8")

            artifact = build_retrieval_artifact(
                graph_path=graph_path,
                gate_report_path=gate_path,
                enable_web=False,
            )

        self.assertEqual(artifact["candidate_count"], 1)
        candidate = artifact["candidates"][0]
        self.assertEqual(candidate["claim_id"], "claim_keep")
        self.assertEqual(candidate["results"], [])
        self.assertTrue(any(target["target_type"] == "icsd_number" for target in candidate["targets"]))


if __name__ == "__main__":
    unittest.main()
