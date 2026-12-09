"""Structured schema for edge minimality audits."""

from __future__ import annotations


MINIMALITY_AUDIT_JSON_SCHEMA: dict = {
    "name": "minimality_audit_response",
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "edge_reviews": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "source": {"type": "string"},
                        "target": {"type": "string"},
                        "edge_type": {"type": "string", "enum": ["supported_by", "proven_by"]},
                        "verdict": {
                            "type": "string",
                            "enum": ["necessary", "redundant_in_context"],
                        },
                        "one_line_reason": {"type": "string"},
                    },
                    "required": ["source", "target", "edge_type", "verdict", "one_line_reason"],
                },
            },
            "summary": {"type": "string"},
        },
        "required": ["edge_reviews", "summary"],
    },
}
