from __future__ import annotations

import unittest

from scimmr.construction.schemas.argument_graph import ARGUMENT_GRAPH_JSON_SCHEMA
from scimmr.construction.schemas.multihop_qa import (
    MULTIHOP_QA_EVIDENCE_DIALOGUE_SAMPLE_JSON_SCHEMA,
    MULTIHOP_QA_PLANNER_JSON_SCHEMA,
    MULTIHOP_QA_QUESTION_JSON_SCHEMA,
    MULTIHOP_QA_STANDARD_JSON_SCHEMA,
)


class StructuredSchemaCompatibilityTests(unittest.TestCase):
    def test_node_item_requires_all_declared_properties(self) -> None:
        node_item = ARGUMENT_GRAPH_JSON_SCHEMA["schema"]["properties"]["nodes"]["items"]
        self.assertEqual(
            set(node_item["required"]),
            set(node_item["properties"]),
        )

    def test_node_attributes_schema_requires_all_declared_properties(self) -> None:
        attrs = ARGUMENT_GRAPH_JSON_SCHEMA["schema"]["properties"]["nodes"]["items"]["properties"]["attributes"]
        self.assertFalse(attrs["additionalProperties"])
        self.assertEqual(
            set(attrs["required"]),
            set(attrs["properties"]),
        )

    def test_edge_schema_requires_all_declared_properties(self) -> None:
        edge_item = ARGUMENT_GRAPH_JSON_SCHEMA["schema"]["properties"]["edges"]["items"]
        self.assertEqual(
            set(edge_item["required"]),
            set(edge_item["properties"]),
        )

    def test_multihop_question_schema_requires_all_declared_properties(self) -> None:
        schema = MULTIHOP_QA_QUESTION_JSON_SCHEMA["schema"]
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["required"]), set(schema["properties"]))

    def test_multihop_standard_step_schema_requires_all_declared_properties(self) -> None:
        items = MULTIHOP_QA_STANDARD_JSON_SCHEMA["schema"]["properties"]["trajectory_steps"]["items"]
        self.assertFalse(items["additionalProperties"])
        self.assertEqual(set(items["required"]), set(items["properties"]))

    def test_multihop_evidence_dialogue_key_region_schema_uses_single_bbox_array(self) -> None:
        schema = MULTIHOP_QA_EVIDENCE_DIALOGUE_SAMPLE_JSON_SCHEMA["schema"]
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["required"]), set(schema["properties"]))
        key_region = schema["properties"]["key_region"]
        self.assertEqual(key_region["type"], "array")
        self.assertEqual(key_region["items"]["type"], "number")
        self.assertEqual(key_region["minItems"], 4)
        self.assertEqual(key_region["maxItems"], 4)
        sample_item = schema["properties"]["samples"]["items"]
        self.assertFalse(sample_item["additionalProperties"])
        self.assertEqual(set(sample_item["required"]), set(sample_item["properties"]))
        self.assertNotIn("key_region", sample_item["properties"])

    def test_multihop_planner_schema_matches_current_minimal_planner_contract(self) -> None:
        schema = MULTIHOP_QA_PLANNER_JSON_SCHEMA["schema"]
        self.assertNotIn("reference_search_handles", schema["properties"])
        self.assertNotIn("linked_search_handles", schema["properties"]["evidence_dialogues"]["items"]["properties"])
        self.assertEqual(set(schema["required"]), set(schema["properties"]))


if __name__ == "__main__":
    unittest.main()
