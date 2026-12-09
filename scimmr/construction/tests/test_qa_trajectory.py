from __future__ import annotations

import unittest

from scimmr.construction.core.qa.trajectory import (
    build_gold_derivation,
    build_preferred_claim_execution_plan,
    build_preferred_claim_trajectory,
)
from scimmr.construction.tests.qa_fixtures import sample_doc, sample_proven


class QATrajectoryTests(unittest.TestCase):
    def test_build_preferred_claim_trajectory(self) -> None:
        doc = sample_doc()
        proven = sample_proven()
        trajectory = build_preferred_claim_trajectory(
            doc,
            proven,
            witness=set(proven),
            focal_claim_id="claim_pref",
        )
        self.assertIsNotNone(trajectory)
        self.assertEqual(trajectory["preferred_claim_id"], "claim_pref")
        self.assertEqual(
            [step["derived_node_id"] for step in trajectory["steps"]],
            ["evidence_a", "claim_mid", "evidence_b", "claim_pref"],
        )
        self.assertEqual(trajectory["steps"][2]["source_basis_ids"], ["basis_common"])

    def test_build_preferred_claim_execution_plan_preserves_dependencies(self) -> None:
        doc = sample_doc()
        proven = sample_proven()
        trajectory = build_preferred_claim_trajectory(
            doc,
            proven,
            witness=set(proven),
            focal_claim_id="claim_pref",
        )
        self.assertIsNotNone(trajectory)
        plan = build_preferred_claim_execution_plan(trajectory)
        self.assertIsNotNone(plan)
        self.assertEqual(plan["steps"][0]["step_kind"], "observation")
        self.assertEqual(plan["steps"][1]["step_kind"], "intermediate_claim")
        self.assertEqual(plan["steps"][-1]["step_kind"], "final_claim")
        self.assertEqual(plan["steps"][-1]["dependency_step_ids"], [2, 3])
        self.assertTrue(plan["steps"][-1]["requires_all_inputs"])

    def test_gold_derivation_embeds_preferred_claim_trajectory(self) -> None:
        doc = sample_doc()
        proven = sample_proven()
        result = build_gold_derivation(
            doc,
            ["figure_ref_1", "table_ref_1"],
            proven,
            witness=set(proven),
            focal_claim_id="claim_pref",
        )
        trajectory = result.get("preferred_claim_trajectory")
        self.assertIsInstance(trajectory, dict)
        self.assertEqual(trajectory["preferred_claim_id"], "claim_pref")
        plan = result.get("preferred_claim_execution_plan")
        self.assertIsInstance(plan, dict)
        self.assertEqual(plan["preferred_claim_id"], "claim_pref")
    def test_preferred_claim_trajectory_uses_visual_evidence_text(self) -> None:
        doc = sample_doc()
        for node in doc["nodes"]:
            if node.get("id") == "evidence_a":
                node["visual_evidence_text"] = "Visual observation A"
        proven = sample_proven()
        trajectory = build_preferred_claim_trajectory(
            doc,
            proven,
            witness=set(proven),
            focal_claim_id="claim_pref",
        )
        self.assertIsNotNone(trajectory)
        self.assertEqual(trajectory["steps"][0]["derived_statement"], "Visual observation A")


if __name__ == "__main__":
    unittest.main()
