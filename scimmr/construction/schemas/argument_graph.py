"""Structured schemas for argument graph extraction and repair."""

from __future__ import annotations

from scimmr.construction.schemas.common import attributes_schema, nullable_enum_schema, nullable_string_schema


ARGUMENT_GRAPH_JSON_SCHEMA: dict = {
    "name": "argument_graph_response",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "nodes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "id": {"type": "string"},
                        "type": {
                            "type": "string",
                            "enum": [
                                "claim",
                                "evidence",
                                "figure_ref",
                                "table_ref",
                                "established_basis",
                            ],
                        },
                        "label": {"type": "string"},
                        "attributes": attributes_schema(),
                    },
                    "required": ["id", "type", "label", "attributes"],
                },
            },
            "edges": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "source": {"type": "string"},
                        "target": {"type": "string"},
                        "type": {"type": "string", "enum": ["supported_by", "proven_by"]},
                        "rationale": {"type": "string"},
                    },
                    "required": ["source", "target", "type", "rationale"],
                },
            },
        },
        "required": ["nodes", "edges"],
    },
}


REFERENCE_LINK_BATCH_JSON_SCHEMA: dict = {
    "name": "reference_link_batch_response",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "matches": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "graph_ref_id": {"type": "string"},
                        "matched_candidate_id": {"type": ["string", "null"]},
                        "confidence": nullable_enum_schema(["high", "medium", "low"]),
                        "rationale": {"type": "string"},
                        "alternative_candidate_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "needs_visual_disambiguation": {"type": "boolean"},
                    },
                    "required": [
                        "graph_ref_id",
                        "matched_candidate_id",
                        "confidence",
                        "rationale",
                        "alternative_candidate_ids",
                        "needs_visual_disambiguation",
                    ],
                },
            },
        },
        "required": ["matches"],
    },
}


REFERENCE_LINK_VISUAL_REVIEW_JSON_SCHEMA: dict = {
    "name": "reference_link_visual_review_response",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "graph_ref_id": {"type": "string"},
            "matched_candidate_id": {"type": ["string", "null"]},
            "confidence": nullable_enum_schema(["high", "medium", "low"]),
            "rationale": {"type": "string"},
            "reviewed_candidate_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": [
            "graph_ref_id",
            "matched_candidate_id",
            "confidence",
            "rationale",
            "reviewed_candidate_ids",
        ],
    },
}


ARGUMENT_REPAIR_JSON_SCHEMA: dict = {
    "name": "argument_graph_repair_response",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "nodes_to_add": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "id": {"type": "string"},
                        "type": {"type": "string", "enum": ["claim", "evidence"]},
                        "label": {"type": "string"},
                        "attributes": attributes_schema(),
                        "confidence": nullable_enum_schema(["high", "medium", "low"]),
                    },
                    "required": ["id", "type", "label", "attributes", "confidence"],
                },
            },
            "edges_to_add": ARGUMENT_GRAPH_JSON_SCHEMA["schema"]["properties"]["edges"],
            "invalid_edge_indices_to_remove": {
                "type": "array",
                "items": {"type": "integer"},
            },
        },
        "required": ["nodes_to_add", "edges_to_add", "invalid_edge_indices_to_remove"],
    },
}


REFERENCE_EVIDENCE_VISUAL_REWRITE_JSON_SCHEMA: dict = {
    "name": "reference_evidence_visual_rewrite_response",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "evidence_id": {"type": "string"},
                        "selected_ref_id": {"type": ["string", "null"]},
                        "support_status": {
                            "type": "string",
                            "enum": ["supported", "weak", "unsupported", "ambiguous"],
                        },
                        "visual_evidence_text": {"type": "string"},
                        "removed_nonvisual_parts": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "observable_elements": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "rationale": {"type": "string"},
                        "confidence": {"type": "number"},
                    },
                    "required": [
                        "evidence_id",
                        "selected_ref_id",
                        "support_status",
                        "visual_evidence_text",
                        "removed_nonvisual_parts",
                        "observable_elements",
                        "rationale",
                        "confidence",
                    ],
                },
            },
        },
        "required": ["items"],
    },
}


REFERENCE_CONTEXT_CARD_JSON_SCHEMA: dict = {
    "name": "reference_context_cards_response",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "cards": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "reference_id": {"type": "string"},
                        "introduction": nullable_string_schema(),
                    },
                    "required": ["reference_id", "introduction"],
                },
            }
        },
        "required": ["cards"],
    },
}
