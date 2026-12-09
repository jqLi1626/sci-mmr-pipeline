from __future__ import annotations


def sample_doc() -> dict:
    return {
        "article_id": "demo",
        "article_summary": "demo summary",
        "nodes": [
            {
                "id": "figure_ref_1",
                "type": "figure_ref",
                "label": "Training-curve comparison for the main methods.",
                "caption_text": "Figure 7. Training-curve comparison for the main methods.",
                "media_path": "/tmp/manual_cand_001.png",
                "introduction": "Training-curve comparison for the main methods. Methods are compared on the same benchmark with the same evaluation metric.",
                "attributes": {"citation": "Figure 7", "detail": None, "quote": None, "rationale": None},
            },
            {
                "id": "table_ref_1",
                "type": "table_ref",
                "label": "Benchmark summary table for the evaluated variants.",
                "caption_text": "Table 11. Benchmark summary table for the evaluated variants.",
                "media_path": "/tmp/manual_cand_002.png",
                "introduction": "Benchmark summary table for the evaluated variants. The table reports the same task with multiple variants and the reported score metric.",
                "attributes": {"citation": "Table 11", "detail": None, "quote": None, "rationale": None},
            },
            {"id": "basis_common", "type": "established_basis", "label": "Common knowledge"},
            {"id": "evidence_a", "type": "evidence", "label": "Observation A"},
            {"id": "claim_mid", "type": "claim", "label": "Intermediate claim"},
            {"id": "evidence_b", "type": "evidence", "label": "Observation B"},
            {"id": "claim_pref", "type": "claim", "label": "Preferred claim"},
        ],
        "edges": [
            {"source": "evidence_a", "target": "figure_ref_1", "type": "proven_by"},
            {"source": "claim_pref", "target": "claim_mid", "type": "supported_by"},
            {"source": "claim_mid", "target": "evidence_a", "type": "supported_by"},
            {"source": "evidence_b", "target": "table_ref_1", "type": "proven_by"},
            {"source": "evidence_b", "target": "basis_common", "type": "proven_by"},
            {"source": "claim_pref", "target": "evidence_b", "type": "supported_by"},
        ],
    }


def sample_proven() -> set[str]:
    return {
        "figure_ref_1",
        "table_ref_1",
        "basis_common",
        "evidence_a",
        "claim_mid",
        "evidence_b",
        "claim_pref",
    }


def sample_gold_derivation() -> dict:
    return {
        "focal_claim_id": "claim_pref",
        "preferred_claim_trajectory": {
            "preferred_claim_id": "claim_pref",
            "preferred_claim_label": "Preferred claim",
            "steps": [
                {
                    "step": 1,
                    "derived_node_id": "evidence_a",
                    "derived_node_type": "evidence",
                    "derived_statement": "Observation A",
                    "source_node_ids": ["figure_ref_1"],
                    "source_reference_ids": ["figure_ref_1"],
                    "source_basis_ids": [],
                },
                {
                    "step": 2,
                    "derived_node_id": "evidence_b",
                    "derived_node_type": "evidence",
                    "derived_statement": "Observation B",
                    "source_node_ids": ["table_ref_1", "basis_common"],
                    "source_reference_ids": ["table_ref_1"],
                    "source_basis_ids": ["basis_common"],
                },
                {
                    "step": 3,
                    "derived_node_id": "claim_mid",
                    "derived_node_type": "claim",
                    "derived_statement": "Intermediate claim",
                    "source_node_ids": ["evidence_a"],
                    "source_reference_ids": [],
                    "source_basis_ids": [],
                },
                {
                    "step": 4,
                    "derived_node_id": "claim_pref",
                    "derived_node_type": "claim",
                    "derived_statement": "Preferred claim",
                    "source_node_ids": ["claim_mid", "evidence_b"],
                    "source_reference_ids": [],
                    "source_basis_ids": [],
                },
            ],
        },
        "preferred_claim_execution_plan": {
            "preferred_claim_id": "claim_pref",
            "preferred_claim_label": "Preferred claim",
            "steps": [
                {
                    "step": 1,
                    "step_kind": "observation",
                    "derived_node_id": "evidence_a",
                    "derived_node_type": "evidence",
                    "derived_statement": "Observation A",
                    "source_node_ids": ["figure_ref_1"],
                    "source_reference_ids": ["figure_ref_1"],
                    "source_basis_ids": [],
                    "dependency_step_ids": [],
                    "requires_all_inputs": True,
                },
                {
                    "step": 2,
                    "step_kind": "observation",
                    "derived_node_id": "evidence_b",
                    "derived_node_type": "evidence",
                    "derived_statement": "Observation B",
                    "source_node_ids": ["table_ref_1", "basis_common"],
                    "source_reference_ids": ["table_ref_1"],
                    "source_basis_ids": ["basis_common"],
                    "dependency_step_ids": [],
                    "requires_all_inputs": True,
                },
                {
                    "step": 3,
                    "step_kind": "intermediate_claim",
                    "derived_node_id": "claim_mid",
                    "derived_node_type": "claim",
                    "derived_statement": "Intermediate claim",
                    "source_node_ids": ["evidence_a"],
                    "source_reference_ids": [],
                    "source_basis_ids": [],
                    "dependency_step_ids": [1],
                    "requires_all_inputs": True,
                },
                {
                    "step": 4,
                    "step_kind": "final_claim",
                    "derived_node_id": "claim_pref",
                    "derived_node_type": "claim",
                    "derived_statement": "Preferred claim",
                    "source_node_ids": ["claim_mid", "evidence_b"],
                    "source_reference_ids": [],
                    "source_basis_ids": [],
                    "dependency_step_ids": [2, 3],
                    "requires_all_inputs": True,
                },
            ],
        },
    }
