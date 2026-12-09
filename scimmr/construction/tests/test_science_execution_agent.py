from __future__ import annotations

import unittest

from scimmr.construction.core.qa.retrieval_adapter import RetrievalResult, RetrievalTarget
from scimmr.construction.core.qa.science_execution_agent import run_science_execution_agent


class ScienceExecutionAgentTests(unittest.TestCase):
    def test_agent_freezes_retrieval_and_execution_trace(self) -> None:
        target = RetrievalTarget(
            target_type="rruff_raman_query",
            query="SiO2 Raman reference",
            source_hint="spectral reference",
            required_for="claim_spectrum",
        )
        candidate = {
            "source_graph": "graph.json",
            "focal_claim_id": "claim_spectrum",
            "selected_reference_ids": ["image_1", "image_2"],
        }
        plan = {
            "artifact_type": "science_tool_plan_artifact",
            "tool_family": "spectroscopy",
            "tool_reasoning_role": "execution_enabling_retrieval",
            "subgraph_integration": "connected",
            "tool_dependent_intermediate_conclusion": "A machine-readable spectrum can support peak matching.",
            "expected_operations": ["retrieve spectrum text", "extract peaks"],
        }

        def fake_retriever(_target: RetrievalTarget) -> list[RetrievalResult]:
            return [
                RetrievalResult(
                    target={
                        "target_type": _target.target_type,
                        "query": _target.query,
                        "source_hint": _target.source_hint,
                        "required_for": _target.required_for,
                    },
                    status="ok",
                    source="rruff_spectrum_text",
                    url="https://example.test/spectrum.txt",
                    data="100 0\n101 1\n102 0\n",
                )
            ]

        def fake_runner(retrieval_artifact: dict) -> dict:
            result_target = retrieval_artifact["candidates"][0]["results"][0]["target"]
            return {
                "artifact_type": "code_audit_science_tool_artifact",
                "candidate_count": 1,
                "candidates": [
                    {
                        "claim_id": "claim_spectrum",
                        "science_result_count": 1,
                        "science_results": [
                            {
                                "tool_family": "spectroscopy",
                                "operation": "scipy_peak_summary",
                                "status": "ok",
                                "target": result_target,
                                "result": {"peak_count": 1, "peaks_preview": [{"x": 101.0}]},
                                "error": "",
                            }
                        ],
                    }
                ],
            }

        out = run_science_execution_agent(
            candidate=candidate,
            plan_artifact=plan,
            targets=[target],
            enable_web=True,
            timeout=1,
            retriever=fake_retriever,
            science_tool_runner=fake_runner,
        )

        retrieval = out["code_audit_retrieval_artifact"]
        trace = out["science_execution_trace_artifact"]
        self.assertEqual(retrieval["candidates"][0]["results"][0]["status"], "ok")
        self.assertEqual(trace["artifact_type"], "science_execution_agent_trace")
        self.assertEqual(trace["retrieval_success_count"], 1)
        self.assertEqual(trace["execution_success_count"], 1)
        self.assertEqual(trace["agent_status"], "execution_completed")
        self.assertEqual(trace["retrieval_trace"][0]["payload_type"], "text")
        self.assertEqual(trace["execution_trace"][0]["operation"], "scipy_peak_summary")
        self.assertEqual(trace["execution_trace"][0]["code_trace"]["entrypoint"], "_run_spectrum_text")


if __name__ == "__main__":
    unittest.main()
