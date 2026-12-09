"""Structured schemas for multihop QA generation."""

from __future__ import annotations

from scimmr.construction.core.qa.constants import QUESTION_RUBRIC_DIMENSIONS


def _execution_plan_step_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "step": {"type": "integer"},
            "step_kind": {
                "type": "string",
                "enum": ["observation", "intermediate_claim", "final_claim"],
            },
            "derived_node_id": {"type": "string"},
            "derived_node_type": {
                "type": "string",
                "enum": ["evidence", "claim"],
            },
            "derived_statement": {"type": "string"},
            "source_node_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
            "source_reference_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
            "source_basis_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
            "dependency_step_ids": {
                "type": "array",
                "items": {"type": "integer"},
            },
            "requires_all_inputs": {"type": "boolean"},
        },
        "required": [
            "step",
            "step_kind",
            "derived_node_id",
            "derived_node_type",
            "derived_statement",
            "source_node_ids",
            "source_reference_ids",
            "source_basis_ids",
            "dependency_step_ids",
            "requires_all_inputs",
        ],
    }


def _response_requirements_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "min_intermediate_conclusions": {"type": "integer", "minimum": 1},
            "require_evidence_attribution": {"type": "boolean"},
            "require_dependency_explanation": {"type": "boolean"},
            "forbid_direct_final_only": {"type": "boolean"},
        },
        "required": [
            "min_intermediate_conclusions",
            "require_evidence_attribution",
            "require_dependency_explanation",
            "forbid_direct_final_only",
        ],
    }


def _dependency_pair_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "from_node_id": {"type": "string"},
            "to_node_id": {"type": "string"},
        },
        "required": ["from_node_id", "to_node_id"],
    }


def _rubric_dimension_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "raw_score": {"type": "number", "minimum": 0},
            "max_score": {"type": "number", "exclusiveMinimum": 0},
            "normalized_score": {"type": "number", "minimum": 0, "maximum": 1},
            "weight": {"type": "number", "minimum": 0},
        },
        "required": [
            "raw_score",
            "max_score",
            "normalized_score",
            "weight",
        ],
    }


def _rubric_issue_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "dimension": {"type": "string", "enum": list(QUESTION_RUBRIC_DIMENSIONS)},
            "severity": {"type": "string", "enum": ["low", "medium", "high"]},
            "reason": {"type": "string"},
            "fix": {"type": "string"},
        },
        "required": ["dimension", "severity", "reason", "fix"],
    }


def _observation_question_sample_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "sample_index": {"type": "integer"},
            "observation_question": {"type": "string"},
        },
        "required": ["sample_index", "observation_question"],
    }


def _search_handle_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "handle": {"type": "string"},
            "handle_type": {"type": "string"},
            "visible_in_reference_id": {"type": "string"},
            "why_search_may_help": {"type": "string"},
            "query_hint": {"type": "string"},
        },
        "required": [
            "handle",
            "handle_type",
            "visible_in_reference_id",
            "why_search_may_help",
            "query_hint",
        ],
    }


def _evidence_dialogue_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "step": {"type": "integer"},
            "derived_node_id": {"type": "string"},
            "derived_statement": {"type": "string"},
            "source_reference_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
            "source_basis_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
            "key_region": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
                "description": "Single bounding box in normalized coordinates [x_min, y_min, x_max, y_max], where values are between 0 and 1",
            },
            "sample_count": {"type": "integer", "minimum": 1},
            "samples": {
                "type": "array",
                "items": _observation_question_sample_schema(),
            },
        },
        "required": [
            "step",
            "derived_node_id",
            "derived_statement",
            "source_reference_ids",
            "source_basis_ids",
            "key_region",
            "sample_count",
            "samples",
        ],
    }


def _transition_bridge_schema() -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "step": {"type": "integer"},
            "derived_node_id": {"type": "string"},
            "bridge_question": {"type": "string"},
            "support_status": {
                "type": "string",
                "enum": ["sufficient", "insufficient"],
            },
            "support_gap_rationale": {"type": "string"},
            "missing_knowledge_units": {
                "type": "array",
                "items": {"type": "string"},
            },
            "covered_basis_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": [
            "step",
            "derived_node_id",
            "bridge_question",
            "support_status",
            "support_gap_rationale",
            "missing_knowledge_units",
            "covered_basis_ids",
        ],
    }


def _trajectory_step_schema() -> dict:
    props = dict(_execution_plan_step_schema()["properties"])
    props["summary"] = {"type": "string"}
    required = list(_execution_plan_step_schema()["required"]) + ["summary"]
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": props,
        "required": required,
    }


MULTIHOP_QA_QUESTION_JSON_SCHEMA: dict = {
    "name": "multihop_qa_question_response",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "question": {"type": "string"},
            "involved_reference_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
            "response_requirements": _response_requirements_schema(),
        },
        "required": [
            "question",
            "involved_reference_ids",
            "response_requirements",
        ],
    },
}


MULTIHOP_QA_PLANNER_JSON_SCHEMA: dict = {
    "name": "multihop_qa_planner_response",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "preferred_claim_id": {"type": "string"},
            "preferred_claim_label": {"type": "string"},
            "evidence_dialogues": {
                "type": "array",
                "items": _evidence_dialogue_schema(),
            },
            "transition_bridges": {
                "type": "array",
                "items": _transition_bridge_schema(),
            },
            "final_question_family": {"type": "string"},
        },
        "required": [
            "preferred_claim_id",
            "preferred_claim_label",
            "evidence_dialogues",
            "transition_bridges",
            "final_question_family",
        ],
    },
}


MULTIHOP_QA_EVIDENCE_DIALOGUE_SAMPLE_JSON_SCHEMA: dict = {
    "name": "multihop_qa_evidence_dialogue_sample_response",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "step": {"type": "integer"},
            "derived_node_id": {"type": "string"},
            "key_region": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
            "sample_count": {"type": "integer", "minimum": 1},
            "samples": {
                "type": "array",
                "items": _observation_question_sample_schema(),
            },
        },
        "required": ["step", "derived_node_id", "key_region", "sample_count", "samples"],
    },
}


MULTIHOP_QA_TRANSITION_BRIDGE_JSON_SCHEMA: dict = {
    "name": "multihop_qa_transition_bridge_response",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "step": {"type": "integer"},
            "derived_node_id": {"type": "string"},
            "bridge_question": {"type": "string"},
            "support_status": {
                "type": "string",
                "enum": ["sufficient", "insufficient"],
            },
            "support_gap_rationale": {"type": "string"},
            "missing_knowledge_units": {
                "type": "array",
                "items": {"type": "string"},
            },
            "covered_basis_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": [
            "step",
            "derived_node_id",
            "bridge_question",
            "support_status",
            "support_gap_rationale",
            "missing_knowledge_units",
            "covered_basis_ids",
        ],
    },
}


MULTIHOP_QA_QUESTION_RUBRIC_JSON_SCHEMA: dict = {
    "name": "multihop_qa_question_rubric_response",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "dimensions": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "anchor_coverage": _rubric_dimension_schema(),
                    "anchor_localization": _rubric_dimension_schema(),
                    "evidence_path_coverage": _rubric_dimension_schema(),
                    "reasoning_dependency": _rubric_dimension_schema(),
                    "target_specificity": _rubric_dimension_schema(),
                    "stem_naturalness": _rubric_dimension_schema(),
                    "non_leakage": _rubric_dimension_schema(),
                    "answer_shaping": _rubric_dimension_schema(),
                },
                "required": list(QUESTION_RUBRIC_DIMENSIONS),
            },
            "overall_score": {"type": "number", "minimum": 0, "maximum": 100},
            "rewrite_recommended": {"type": "boolean"},
            "summary": {"type": "string"},
            "issues": {
                "type": "array",
                "items": _rubric_issue_schema(),
                "maxItems": 5,
            },
        },
        "required": ["dimensions", "overall_score", "rewrite_recommended", "summary", "issues"],
    },
}


MULTIHOP_QA_STANDARD_JSON_SCHEMA: dict = {
    "name": "multihop_qa_standard_response",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "preferred_claim_id": {"type": "string"},
            "answer": {"type": "string"},
            "reasoning_outline": {"type": "string"},
            "involved_reference_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
            "required_intermediate_node_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
            "dependency_pairs": {
                "type": "array",
                "items": _dependency_pair_schema(),
            },
            "trajectory_steps": {
                "type": "array",
                "items": _trajectory_step_schema(),
            },
        },
        "required": [
            "preferred_claim_id",
            "answer",
            "reasoning_outline",
            "involved_reference_ids",
            "required_intermediate_node_ids",
            "dependency_pairs",
            "trajectory_steps",
        ],
    },
}
