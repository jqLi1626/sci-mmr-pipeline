from __future__ import annotations

import unittest
from unittest.mock import patch

from scimmr.construction.core.qa.subgraph import (
    best_claim_witness_under_ref_constraints,
    enumerate_claim_witness_candidates,
    select_diverse_claim_witness_candidates,
)


class QASubgraphTests(unittest.TestCase):
    def test_best_claim_witness_under_ref_constraints_randomizes_across_all_ref_eligible_claims(self) -> None:
        doc = {
            "nodes": [
                {"id": "figure_ref_1", "type": "figure_ref"},
                {"id": "figure_ref_2", "type": "figure_ref"},
                {"id": "table_ref_1", "type": "table_ref"},
                {"id": "basis_common", "type": "established_basis"},
                {"id": "evidence_a", "type": "evidence"},
                {"id": "evidence_b", "type": "evidence"},
                {"id": "evidence_c", "type": "evidence"},
                {"id": "claim_small", "type": "claim"},
                {"id": "claim_large", "type": "claim"},
            ],
            "edges": [
                {"source": "evidence_a", "target": "figure_ref_1", "type": "proven_by"},
                {"source": "evidence_b", "target": "figure_ref_2", "type": "proven_by"},
                {"source": "evidence_c", "target": "table_ref_1", "type": "proven_by"},
                {"source": "evidence_c", "target": "basis_common", "type": "proven_by"},
                {"source": "claim_small", "target": "evidence_a", "type": "supported_by"},
                {"source": "claim_small", "target": "evidence_b", "type": "supported_by"},
                {"source": "claim_large", "target": "claim_small", "type": "supported_by"},
                {"source": "claim_large", "target": "evidence_c", "type": "supported_by"},
            ],
        }

        with patch("scimmr.construction.core.qa.subgraph.random.choice") as choice_mock:
            choice_mock.side_effect = lambda items: items[0]
            claim_id, witness, refs = best_claim_witness_under_ref_constraints(
                doc,
                ref_count_min=2,
                ref_count_max=5,
            )

        sampled_candidates = choice_mock.call_args.args[0]
        self.assertEqual({item[0] for item in sampled_candidates}, {"claim_small", "claim_large"})
        self.assertEqual(claim_id, "claim_small")
        self.assertEqual(
            witness,
            {"claim_small", "evidence_a", "evidence_b", "figure_ref_1", "figure_ref_2"},
        )
        self.assertEqual(refs, ["figure_ref_1", "figure_ref_2"])

    def test_best_claim_witness_under_ref_constraints_excludes_ref_count_outliers(self) -> None:
        doc = {
            "nodes": [
                {"id": "figure_ref_1", "type": "figure_ref"},
                {"id": "figure_ref_2", "type": "figure_ref"},
                {"id": "figure_ref_3", "type": "figure_ref"},
                {"id": "evidence_a", "type": "evidence"},
                {"id": "evidence_b", "type": "evidence"},
                {"id": "evidence_c", "type": "evidence"},
                {"id": "claim_single", "type": "claim"},
                {"id": "claim_left_mid", "type": "claim"},
                {"id": "claim_left_top", "type": "claim"},
                {"id": "claim_right_mid", "type": "claim"},
                {"id": "claim_right_top", "type": "claim"},
                {"id": "claim_three_refs", "type": "claim"},
            ],
            "edges": [
                {"source": "evidence_a", "target": "figure_ref_1", "type": "proven_by"},
                {"source": "evidence_b", "target": "figure_ref_2", "type": "proven_by"},
                {"source": "evidence_c", "target": "figure_ref_3", "type": "proven_by"},
                {"source": "claim_single", "target": "evidence_a", "type": "supported_by"},
                {"source": "claim_left_mid", "target": "evidence_a", "type": "supported_by"},
                {"source": "claim_left_top", "target": "claim_left_mid", "type": "supported_by"},
                {"source": "claim_left_top", "target": "evidence_b", "type": "supported_by"},
                {"source": "claim_right_mid", "target": "evidence_b", "type": "supported_by"},
                {"source": "claim_right_top", "target": "claim_right_mid", "type": "supported_by"},
                {"source": "claim_right_top", "target": "evidence_a", "type": "supported_by"},
                {"source": "claim_three_refs", "target": "claim_left_top", "type": "supported_by"},
                {"source": "claim_three_refs", "target": "claim_right_top", "type": "supported_by"},
                {"source": "claim_three_refs", "target": "evidence_c", "type": "supported_by"},
            ],
        }

        with patch("scimmr.construction.core.qa.subgraph.random.choice") as choice_mock:
            choice_mock.side_effect = lambda items: items[-1]
            claim_id, witness, refs = best_claim_witness_under_ref_constraints(
                doc,
                ref_count_min=2,
                ref_count_max=2,
            )

        sampled_candidates = choice_mock.call_args.args[0]
        self.assertEqual({item[0] for item in sampled_candidates}, {"claim_left_top", "claim_right_top"})
        self.assertEqual(claim_id, "claim_right_top")
        self.assertEqual(refs, ["figure_ref_1", "figure_ref_2"])
        self.assertIn("claim_right_mid", witness)

    def test_enumerate_claim_witness_candidates_records_depth_and_ref_count(self) -> None:
        doc = {
            "nodes": [
                {"id": "figure_ref_1", "type": "figure_ref"},
                {"id": "figure_ref_2", "type": "figure_ref"},
                {"id": "evidence_a", "type": "evidence"},
                {"id": "evidence_b", "type": "evidence"},
                {"id": "claim_mid", "type": "claim"},
                {"id": "claim_top", "type": "claim"},
            ],
            "edges": [
                {"source": "evidence_a", "target": "figure_ref_1", "type": "proven_by"},
                {"source": "evidence_b", "target": "figure_ref_2", "type": "proven_by"},
                {"source": "claim_mid", "target": "evidence_a", "type": "supported_by"},
                {"source": "claim_mid", "target": "evidence_b", "type": "supported_by"},
                {"source": "claim_top", "target": "claim_mid", "type": "supported_by"},
            ],
        }

        candidates = enumerate_claim_witness_candidates(doc, ref_count_min=2, ref_count_max=2)

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].claim_id, "claim_top")
        self.assertEqual(candidates[0].reference_ids, ("figure_ref_1", "figure_ref_2"))
        self.assertEqual(candidates[0].reference_count, 2)
        self.assertGreaterEqual(candidates[0].dependency_depth, 3)

    def test_select_diverse_claim_witness_candidates_prefers_depth_ref_count_and_low_overlap(self) -> None:
        doc = {
            "nodes": [
                {"id": "figure_ref_1", "type": "figure_ref"},
                {"id": "figure_ref_2", "type": "figure_ref"},
                {"id": "figure_ref_3", "type": "figure_ref"},
                {"id": "figure_ref_4", "type": "figure_ref"},
                {"id": "evidence_a", "type": "evidence"},
                {"id": "evidence_b", "type": "evidence"},
                {"id": "evidence_c", "type": "evidence"},
                {"id": "evidence_d", "type": "evidence"},
                {"id": "claim_ab", "type": "claim"},
                {"id": "claim_abc", "type": "claim"},
                {"id": "claim_cd", "type": "claim"},
                {"id": "claim_deep_cd", "type": "claim"},
            ],
            "edges": [
                {"source": "evidence_a", "target": "figure_ref_1", "type": "proven_by"},
                {"source": "evidence_b", "target": "figure_ref_2", "type": "proven_by"},
                {"source": "evidence_c", "target": "figure_ref_3", "type": "proven_by"},
                {"source": "evidence_d", "target": "figure_ref_4", "type": "proven_by"},
                {"source": "claim_ab", "target": "evidence_a", "type": "supported_by"},
                {"source": "claim_ab", "target": "evidence_b", "type": "supported_by"},
                {"source": "claim_abc", "target": "claim_ab", "type": "supported_by"},
                {"source": "claim_abc", "target": "evidence_c", "type": "supported_by"},
                {"source": "claim_cd", "target": "evidence_c", "type": "supported_by"},
                {"source": "claim_cd", "target": "evidence_d", "type": "supported_by"},
                {"source": "claim_deep_cd", "target": "claim_cd", "type": "supported_by"},
            ],
        }

        selected = select_diverse_claim_witness_candidates(
            doc,
            ref_count_min=2,
            ref_count_max=3,
            max_candidates=3,
        )

        selected_claims = {item.claim_id for item in selected}
        self.assertIn("claim_abc", selected_claims)
        self.assertIn("claim_deep_cd", selected_claims)
        self.assertLessEqual(len(selected), 3)


if __name__ == "__main__":
    unittest.main()
