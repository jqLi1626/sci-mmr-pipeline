"""subgraph_closure 单元测试（标准库 unittest）。"""

from __future__ import annotations

import unittest

from scimmr.construction.subgraph_closure import (
    build_incoming_support_src_types,
    expand_support_closure,
    subgraph_quality_metrics,
)


class TestExpandSupportClosure(unittest.TestCase):
    def test_claim_pulls_all_supported_by_sources(self) -> None:
        nodes = [
            {"id": "c1", "type": "claim", "label": "C"},
            {"id": "e1", "type": "evidence", "label": "E1"},
            {"id": "e2", "type": "evidence", "label": "E2"},
        ]
        nb = {n["id"]: n for n in nodes}
        edges = [
            {"source": "c1", "target": "e1", "type": "supported_by"},
            {"source": "c1", "target": "e2", "type": "supported_by"},
        ]
        out = expand_support_closure({"c1"}, edges, nb)
        self.assertEqual(out, {"c1", "e1", "e2"})

    def test_evidence_pulls_all_proven_by_targets(self) -> None:
        nodes = [
            {"id": "e1", "type": "evidence", "label": "E"},
            {"id": "f1", "type": "figure_ref", "label": "F1"},
            {"id": "b1", "type": "established_basis", "label": "B"},
        ]
        nb = {n["id"]: n for n in nodes}
        edges = [
            {"source": "e1", "target": "f1", "type": "proven_by"},
            {"source": "e1", "target": "b1", "type": "proven_by"},
        ]
        out = expand_support_closure({"e1"}, edges, nb)
        self.assertEqual(out, {"e1", "f1", "b1"})

    def test_figure_pulls_evidences_then_claim_closure(self) -> None:
        nodes = [
            {"id": "f1", "type": "figure_ref", "label": "Fig"},
            {"id": "e1", "type": "evidence", "label": "E1"},
            {"id": "e2", "type": "evidence", "label": "E2"},
            {"id": "c1", "type": "claim", "label": "C"},
        ]
        nb = {n["id"]: n for n in nodes}
        edges = [
            {"source": "e1", "target": "f1", "type": "proven_by"},
            {"source": "e2", "target": "f1", "type": "proven_by"},
            {"source": "c1", "target": "e1", "type": "supported_by"},
            {"source": "c1", "target": "e2", "type": "supported_by"},
        ]
        out = expand_support_closure({"f1"}, edges, nb)
        self.assertEqual(out, {"f1", "e1", "e2", "c1"})

    def test_claim_chain_pulls_intermediate_claim(self) -> None:
        nodes = [
            {"id": "c_main", "type": "claim", "label": "Main"},
            {"id": "c_sub", "type": "claim", "label": "Sub"},
            {"id": "e1", "type": "evidence", "label": "E"},
        ]
        nb = {n["id"]: n for n in nodes}
        edges = [
            {"source": "c_main", "target": "c_sub", "type": "supported_by"},
            {"source": "c_sub", "target": "e1", "type": "supported_by"},
        ]
        out = expand_support_closure({"c_main"}, edges, nb)
        self.assertEqual(out, {"c_main", "c_sub", "e1"})

    def test_basis_seed_pulls_supported_claims(self) -> None:
        nodes = [
            {"id": "c_main", "type": "claim", "label": "Main"},
            {"id": "b1", "type": "established_basis", "label": "Basis"},
        ]
        nb = {n["id"]: n for n in nodes}
        edges = [
            {"source": "c_main", "target": "b1", "type": "supported_by"},
        ]
        out = expand_support_closure({"b1"}, edges, nb)
        self.assertEqual(out, {"b1", "c_main"})

    def test_multi_ref_evidence_is_not_pulled_from_ref_seed(self) -> None:
        nodes = [
            {"id": "f1", "type": "figure_ref", "label": "Fig 1"},
            {"id": "t1", "type": "table_ref", "label": "Table 1"},
            {"id": "e_bad", "type": "evidence", "label": "Bad evidence"},
            {"id": "c1", "type": "claim", "label": "Claim"},
        ]
        nb = {n["id"]: n for n in nodes}
        edges = [
            {"source": "e_bad", "target": "f1", "type": "proven_by"},
            {"source": "e_bad", "target": "t1", "type": "proven_by"},
            {"source": "c1", "target": "e_bad", "type": "supported_by"},
        ]
        out = expand_support_closure({"f1"}, edges, nb)
        self.assertEqual(out, {"f1"})


class TestSubgraphQualityMetrics(unittest.TestCase):
    def test_mixed_support_count(self) -> None:
        nodes = [
            {"id": "c1", "type": "claim"},
            {"id": "e1", "type": "evidence"},
            {"id": "c0", "type": "claim"},
        ]
        nb = {n["id"]: n for n in nodes}
        edges = [
            {"source": "c1", "target": "e1", "type": "supported_by"},
            {"source": "c1", "target": "c0", "type": "supported_by"},
        ]
        inc = build_incoming_support_src_types(edges, nb)
        m = subgraph_quality_metrics({"c1", "e1", "c0"}, nb, inc)
        self.assertEqual(m["mixed_support_claim_count"], 1)


if __name__ == "__main__":
    unittest.main()
