from __future__ import annotations

import unittest

from scimmr.construction.core.graph import prompts as graph_prompts
from scimmr.construction.core.qa import prompts as qa_prompts
from scimmr.construction.prompts.registry import (
    get_graph_prompt_bundle,
    get_qa_prompt_bundle,
    resolve_discipline,
    resolve_prompt_profile,
)


class PromptRegistryTests(unittest.TestCase):
    def test_resolve_prompt_profile_maps_test_to_biology(self) -> None:
        self.assertEqual(resolve_discipline("biology"), "biology")
        self.assertEqual(resolve_discipline("chemistry"), "chemistry")
        self.assertEqual(resolve_discipline("computer"), "computer")
        self.assertEqual(resolve_discipline("physics"), "physics")
        self.assertEqual(resolve_discipline("test"), "test")
        self.assertEqual(resolve_prompt_profile("biology"), "biology")
        self.assertEqual(resolve_prompt_profile("chemistry"), "chemistry")
        self.assertEqual(resolve_prompt_profile("computer"), "computer")
        self.assertEqual(resolve_prompt_profile("physics"), "physics")
        self.assertEqual(resolve_prompt_profile("test"), "biology")

    def test_resolve_discipline_rejects_unknown_value(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported discipline"):
            resolve_discipline("math")

    def test_graph_prompt_bundle_contains_expected_symbols(self) -> None:
        biology = get_graph_prompt_bundle("biology")
        chemistry = get_graph_prompt_bundle("chemistry")
        computer = get_graph_prompt_bundle("computer")
        physics = get_graph_prompt_bundle("physics")
        self.assertIn("ARGUMENT_KG_SYSTEM", biology)
        self.assertIn("build_argument_user_prompt", biology)
        self.assertIn("ARGUMENT_KG_SYSTEM", chemistry)
        self.assertIn("build_argument_user_prompt", chemistry)
        self.assertIn("ARGUMENT_KG_SYSTEM", computer)
        self.assertIn("build_argument_user_prompt", computer)
        self.assertIn("ARGUMENT_KG_SYSTEM", physics)
        self.assertIn("build_argument_user_prompt", physics)

    def test_qa_prompt_bundle_contains_expected_symbols(self) -> None:
        biology = get_qa_prompt_bundle("biology")
        chemistry = get_qa_prompt_bundle("chemistry")
        computer = get_qa_prompt_bundle("computer")
        physics = get_qa_prompt_bundle("physics")
        self.assertIn("_QUESTION_SYSTEM", biology)
        self.assertIn("build_question_prompt_from_planner", biology)
        self.assertIn("_QUESTION_SYSTEM", chemistry)
        self.assertIn("build_question_prompt_from_planner", chemistry)
        self.assertIn("_QUESTION_SYSTEM", computer)
        self.assertIn("build_question_prompt_from_planner", computer)
        self.assertIn("_QUESTION_SYSTEM", physics)
        self.assertIn("build_question_prompt_from_planner", physics)

    def test_physics_and_chemistry_prompt_bundles_are_discipline_specific(self) -> None:
        physics = get_qa_prompt_bundle("physics")
        chemistry = get_qa_prompt_bundle("chemistry")
        physics_graph = get_graph_prompt_bundle("physics")
        chemistry_graph = get_graph_prompt_bundle("chemistry")

        self.assertIn("physics research question", physics["_QUESTION_SYSTEM"])
        self.assertIn("physical unknown", physics["_QUESTION_SYSTEM"])
        self.assertIn("physical interpretation", physics["_TRANSITION_BRIDGE_SYSTEM"])
        self.assertIn("basis_regime_interpretation", physics["_TRANSITION_BRIDGE_SYSTEM"])
        self.assertNotIn("computer research question", physics["_QUESTION_SYSTEM"])

        self.assertIn("chemistry research question", chemistry["_QUESTION_SYSTEM"])
        self.assertIn("chemical unknown", chemistry["_QUESTION_SYSTEM"])
        self.assertIn("chemical interpretation", chemistry["_TRANSITION_BRIDGE_SYSTEM"])
        self.assertIn("basis_state_interpretation", chemistry["_TRANSITION_BRIDGE_SYSTEM"])
        self.assertNotIn("computer research question", chemistry["_QUESTION_SYSTEM"])

        self.assertIn("parameters, control conditions, observables", physics_graph["REFERENCE_EVIDENCE_VISUAL_REWRITE_SYSTEM"])
        self.assertNotIn("datasets, methods, metrics, panels", physics_graph["REFERENCE_EVIDENCE_VISUAL_REWRITE_SYSTEM"])
        self.assertIn("compounds, materials, reaction conditions", chemistry_graph["REFERENCE_EVIDENCE_VISUAL_REWRITE_SYSTEM"])
        self.assertNotIn("datasets, methods, metrics, panels", chemistry_graph["REFERENCE_EVIDENCE_VISUAL_REWRITE_SYSTEM"])

    def test_graph_prompt_dispatch_accepts_test_discipline(self) -> None:
        prompt = graph_prompts.build_argument_user_prompt(
            article_id="demo",
            body_text="Demo body",
            reference_inventory_lines="",
            discipline="test",
        )
        self.assertIn("Article id: demo", prompt)

    def test_qa_prompt_dispatch_accepts_test_discipline(self) -> None:
        doc = {"article_id": "demo", "article_summary": "", "nodes": []}
        gold = {
            "preferred_claim_trajectory": {
                "preferred_claim_id": "claim_main",
                "preferred_claim_label": "Main claim",
                "steps": [],
            },
            "preferred_claim_execution_plan": {
                "preferred_claim_id": "claim_main",
                "preferred_claim_label": "Main claim",
                "steps": [],
            },
        }
        planner_payload = {"evidence_dialogues": [], "transition_bridges": []}
        prompt = qa_prompts.build_question_prompt_from_planner(
            doc,
            gold,
            [],
            planner_payload,
            discipline="test",
        )
        self.assertIn("generate only the question stem", prompt)


if __name__ == "__main__":
    unittest.main()
