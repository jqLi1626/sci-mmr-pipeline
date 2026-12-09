from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scimmr.inference.core.compression import CompressedPage, PageCompressionContext, PageCompressionProviderError
from scimmr.inference.core.environment import QAOperationEnvironment
from scimmr.inference.core.search import FetchedPage, PageFetchProviderError, SearchProviderError, SearchResult


def _qa_payload(image_path: str) -> dict:
    return {
        "article_id": "paper-1",
        "discipline": "biology",
        "prompt_profile": "biology",
        "selected_reference_ids": ["image_1"],
        "subgraph": {
            "nodes": [
                {"id": "image_1", "type": "figure_ref", "media_path": image_path, "caption_text": "Figure 1"},
                {"id": "evidence_a", "type": "evidence", "label": "Observation"},
                {"id": "claim_mid", "type": "claim", "label": "Intermediate claim"},
                {"id": "claim_final", "type": "claim", "label": "Final claim"},
            ],
            "edges": [],
        },
        "gold_derivation": {
            "preferred_claim_execution_plan": {
                "steps": [
                    {
                        "step": 1,
                        "step_kind": "observation",
                        "derived_node_id": "evidence_a",
                        "derived_node_type": "evidence",
                        "derived_statement": "Observation",
                        "source_node_ids": ["image_1"],
                        "source_reference_ids": ["image_1"],
                        "source_basis_ids": [],
                        "dependency_step_ids": [],
                        "requires_all_inputs": True,
                    },
                    {
                        "step": 2,
                        "step_kind": "intermediate_claim",
                        "derived_node_id": "claim_mid",
                        "derived_node_type": "claim",
                        "derived_statement": "Intermediate claim",
                        "source_node_ids": ["evidence_a"],
                        "source_reference_ids": ["image_1"],
                        "source_basis_ids": [],
                        "dependency_step_ids": [1],
                        "requires_all_inputs": True,
                    },
                    {
                        "step": 3,
                        "step_kind": "final_claim",
                        "derived_node_id": "claim_final",
                        "derived_node_type": "claim",
                        "derived_statement": "Final claim",
                        "source_node_ids": ["claim_mid"],
                        "source_reference_ids": ["image_1"],
                        "source_basis_ids": [],
                        "dependency_step_ids": [2],
                        "requires_all_inputs": True,
                    },
                ]
            }
        },
        "llm_question_planner": {
            "preferred_claim_id": "claim_final",
            "preferred_claim_label": "Final claim",
            "evidence_dialogues": [
                {
                    "step": 1,
                    "derived_node_id": "evidence_a",
                    "derived_statement": "Observation",
                    "source_reference_ids": ["image_1"],
                    "source_basis_ids": [],
                    "key_region": [0.0, 0.0, 1.0, 1.0],
                    "sample_count": 1,
                    "samples": [{"sample_index": 1, "observation_question": "What do you see?"}],
                }
            ],
            "transition_bridges": [],
        },
        "llm_question": {"question": "Question text"},
    }


class _MockSearchProvider:
    def __init__(self, *, fail: bool = False, results: list[SearchResult] | None = None):
        self.fail = fail
        self.results = results
        self.calls: list[dict[str, int | str]] = []

    def search(self, query: str, *, top_k: int) -> list[SearchResult]:
        self.calls.append({"query": query, "top_k": top_k})
        if self.fail:
            raise SearchProviderError("search_unavailable", "SERPER_API_KEY is not configured")
        if self.results is not None:
            return self.results[:top_k]
        return [
            SearchResult(title=f"Result {index}", url=f"https://example.com/{index}", snippet=query, source="mock")
            for index in range(1, top_k + 1)
        ]


class _MockPageFetchProvider:
    def __init__(self, *, fail_urls: set[str] | None = None):
        self.fail_urls = fail_urls or set()

    def fetch(self, url: str, *, max_chars: int) -> FetchedPage:
        if url in self.fail_urls:
            raise PageFetchProviderError("fetch_failed", "mock failure")
        return FetchedPage(url=url, text=(f"Fetched {url} " * 100)[:max_chars], source="mock")


class _MockPageTextCompressor:
    def __init__(self, *, fail: bool = False):
        self.fail = fail
        self.calls: list[dict[str, int | str]] = []

    def compress(
        self,
        page: FetchedPage,
        *,
        target_chars: int,
        context: PageCompressionContext | None = None,
    ) -> CompressedPage:
        self.calls.append(
            {
                "url": page.url,
                "target_chars": target_chars,
                "task_question": "" if context is None else context.task_question,
                "action_type": "" if context is None else context.action_type,
                "fetch_goal": "" if context is None else context.fetch_goal,
                "search_query": "" if context is None else context.search_query,
                "search_result_title": "" if context is None else context.search_result_title,
                "search_result_snippet": "" if context is None else context.search_result_snippet,
            }
        )
        if self.fail:
            raise PageCompressionProviderError("compression_failed", "mock compression failure")
        text = f"Compressed summary for {page.url}"
        return CompressedPage(
            text=text[:target_chars],
            provider="mock-compressor",
            model="mock-model",
            original_char_count=len(page.text),
            compressed_char_count=min(len(text), target_chars),
            target_char_count=target_chars,
        )


class EnvironmentTests(unittest.TestCase):
    def test_initialize_run_persists_question_prefix_in_task_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 80), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_qa_payload(str(image_path))), encoding="utf-8")

            env = QAOperationEnvironment(root / "run", search_provider=_MockSearchProvider())
            env.initialize_run(qa_path, question_prefix="Prefix text")
            task_payload = json.loads((root / "run" / "task.json").read_text(encoding="utf-8"))

        self.assertEqual(task_payload["question_prefix"], "Prefix text")
        self.assertEqual(task_payload["question"], "Question text")

    def test_crop_image_writes_output_and_pixel_bbox(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 80), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_qa_payload(str(image_path))), encoding="utf-8")

            env = QAOperationEnvironment(root / "run", search_provider=_MockSearchProvider())
            env.initialize_run(qa_path)
            result = env.run_action({"action_type": "crop_image", "ref_id": "image_1", "bbox": [0.1, 0.2, 0.6, 0.7]})

            crop_path = Path(result["observation"]["data"]["cropped_image_path"])
            with Image.open(crop_path) as cropped:
                size = cropped.size

        self.assertTrue(result["observation"]["ok"])
        self.assertEqual(result["observation"]["data"]["pixel_bbox"], [10, 16, 60, 56])
        self.assertEqual(size, (50, 40))

    def test_invalid_bbox_is_rejected_and_logged(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (50, 50), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_qa_payload(str(image_path))), encoding="utf-8")

            env = QAOperationEnvironment(root / "run", search_provider=_MockSearchProvider())
            env.initialize_run(qa_path)
            result = env.run_action({"action_type": "crop_image", "ref_id": "image_1", "bbox": [0.1, 0.2, 0.1, 0.7]})
            trajectory_lines = (root / "run" / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()

        self.assertFalse(result["observation"]["ok"])
        self.assertEqual(result["observation"]["error_code"], "invalid_action")
        self.assertEqual(len(trajectory_lines), 1)

    def test_submit_final_answer_writes_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_qa_payload(str(image_path))), encoding="utf-8")

            env = QAOperationEnvironment(root / "run", search_provider=_MockSearchProvider())
            env.initialize_run(qa_path)
            final_answer = env.run_action({"action_type": "submit_final_answer", "text": "Final conclusion"})
            summary = json.loads((root / "run" / "run_summary.json").read_text(encoding="utf-8"))

        self.assertTrue(final_answer["observation"]["ok"])
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["final_answer"]["text"], "Final conclusion")

    def test_run_summary_tracks_successful_and_failed_env_actions_separately(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            payload = _qa_payload(str(image_path))
            payload["article_id"] = "2602.10693v2"
            qa_path.write_text(json.dumps(payload), encoding="utf-8")

            env = QAOperationEnvironment(root / "run", search_provider=_MockSearchProvider())
            env.initialize_run(qa_path, max_successful_env_actions=3)
            env.run_action({"action_type": "search", "query": "2602.10693 blocked query"})
            env.run_action({"action_type": "submit_final_answer", "text": "Final conclusion"})
            summary = json.loads((root / "run" / "run_summary.json").read_text(encoding="utf-8"))

        self.assertEqual(summary["turn_index"], 2)
        self.assertEqual(summary["env_action_count"], 2)
        self.assertEqual(summary["successful_env_action_count"], 1)
        self.assertEqual(summary["failed_env_action_count"], 1)
        self.assertEqual(summary["max_successful_env_actions"], 3)
        self.assertEqual(summary["interaction_stats"]["successful_env_action_count"], 1)
        self.assertEqual(summary["interaction_stats"]["failed_env_action_count"], 1)

    def test_submit_final_answer_ignores_removed_optional_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_qa_payload(str(image_path))), encoding="utf-8")

            env = QAOperationEnvironment(root / "run", search_provider=_MockSearchProvider())
            env.initialize_run(qa_path)
            final_answer = env.run_action(
                {
                    "action_type": "submit_final_answer",
                    "text": "Final conclusion",
                    "evidence_gap": "Need to state remaining uncertainty clearly",
                    "motivation": "Summarize the grounded answer and note caveats",
                    "expected_gain": "Produce a conclusion that still preserves uncertainty",
                }
            )
            summary = json.loads((root / "run" / "run_summary.json").read_text(encoding="utf-8"))

        self.assertTrue(final_answer["observation"]["ok"])
        self.assertEqual(summary["final_answer"]["text"], "Final conclusion")
        self.assertNotIn("evidence_gap", summary["final_answer"])
        self.assertNotIn("motivation", summary["final_answer"])
        self.assertNotIn("expected_gain", summary["final_answer"])

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_qa_payload(str(image_path))), encoding="utf-8")

            env = QAOperationEnvironment(root / "run", search_provider=_MockSearchProvider(fail=True))
            env.initialize_run(qa_path)
            result = env.run_action({"action_type": "search", "query": "test query"})

        self.assertFalse(result["observation"]["ok"])
        self.assertEqual(result["observation"]["error_code"], "search_unavailable")

    def test_invalid_action_observation_drops_removed_rationale_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_qa_payload(str(image_path))), encoding="utf-8")

            env = QAOperationEnvironment(root / "run", search_provider=_MockSearchProvider())
            env.initialize_run(qa_path)
            result = env.run_action(
                {
                    "action_type": "search",
                    "evidence_gap": "legacy field",
                }
            )

        self.assertFalse(result["observation"]["ok"])
        self.assertEqual(result["observation"]["error_code"], "invalid_action")
        self.assertEqual(result["observation"]["data"], {})

    def test_search_returns_configured_result_count_without_auto_fetch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_qa_payload(str(image_path))), encoding="utf-8")

            env = QAOperationEnvironment(
                root / "run",
                search_provider=_MockSearchProvider(),
                page_fetch_provider=_MockPageFetchProvider(fail_urls={"https://example.com/2"}),
                search_result_count=4,
                fetch_max_chars=80,
            )
            env.initialize_run(qa_path)
            result = env.run_action({"action_type": "search", "query": "test query"})

        data = result["observation"]["data"]
        self.assertTrue(result["observation"]["ok"])
        self.assertEqual(len(data["results"]), 4)
        self.assertEqual(data["results"][0]["url"], "https://example.com/1")
        self.assertEqual(data["blocked_results"], [])
        self.assertEqual(len(result["state"]["fetch_history"]), 0)

    def test_search_can_return_results_without_auto_fetch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_qa_payload(str(image_path))), encoding="utf-8")

            env = QAOperationEnvironment(
                root / "run",
                search_provider=_MockSearchProvider(),
                page_fetch_provider=_MockPageFetchProvider(),
                search_result_count=2,
                fetch_max_chars=80,
            )
            env.initialize_run(qa_path)
            result = env.run_action({"action_type": "search", "query": "test query"})

        data = result["observation"]["data"]
        self.assertTrue(result["observation"]["ok"])
        self.assertEqual(len(data["results"]), 2)
        self.assertEqual(data["results"][0]["url"], "https://example.com/1")
        self.assertNotIn("fetched_pages", data)

    def test_search_rejects_current_paper_query(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            payload = _qa_payload(str(image_path))
            payload["article_id"] = "2602.10693v2"
            qa_path.write_text(json.dumps(payload), encoding="utf-8")
            search_provider = _MockSearchProvider()

            env = QAOperationEnvironment(root / "run", search_provider=search_provider)
            env.initialize_run(qa_path)
            result = env.run_action({"action_type": "search", "query": "2602.10693 VESPO importance sampling"})

        data = result["observation"]["data"]
        self.assertFalse(result["observation"]["ok"])
        self.assertEqual(result["observation"]["error_code"], "blocked_current_paper_query")
        self.assertIn("2602.10693", data["blocked_terms"])
        self.assertEqual(search_provider.calls, [])

    def test_search_blocks_current_paper_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            payload = _qa_payload(str(image_path))
            payload["article_id"] = "2602.10693v2"
            qa_path.write_text(json.dumps(payload), encoding="utf-8")
            results = [
                SearchResult(
                    title="VESPO current paper",
                    url="https://arxiv.org/abs/2602.10693",
                    snippet="current paper",
                    source="mock",
                ),
                SearchResult(
                    title="External importance sampling background",
                    url="https://example.com/off-policy",
                    snippet="importance sampling variance",
                    source="mock",
                ),
            ]

            env = QAOperationEnvironment(
                root / "run",
                search_provider=_MockSearchProvider(results=results),
                page_fetch_provider=_MockPageFetchProvider(),
                search_result_count=2,
            )
            env.initialize_run(qa_path)
            result = env.run_action({"action_type": "search", "query": "VESPO importance sampling"})

        data = result["observation"]["data"]
        self.assertTrue(result["observation"]["ok"])
        self.assertEqual(data["query"], "VESPO importance sampling")
        self.assertEqual(len(data["results"]), 1)
        self.assertEqual(data["results"][0]["url"], "https://example.com/off-policy")
        self.assertEqual(len(data["blocked_results"]), 1)

    def test_fetch_page_blocks_current_paper_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            payload = _qa_payload(str(image_path))
            payload["article_id"] = "10.1101_2022.03.29.486286"
            qa_path.write_text(json.dumps(payload), encoding="utf-8")

            env = QAOperationEnvironment(root / "run", search_provider=_MockSearchProvider())
            env.initialize_run(qa_path)
            result = env.run_action(
                {
                    "action_type": "fetch_page",
                    "url": "https://www.biorxiv.org/content/10.1101/2022.03.29.486286v3.full-text",
                    "reasoning": "Check whether this URL is the current paper's full text.",
                }
            )

        self.assertFalse(result["observation"]["ok"])
        self.assertEqual(result["observation"]["error_code"], "blocked_current_paper_source")

    def test_fetch_page_action_records_page(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_qa_payload(str(image_path))), encoding="utf-8")

            env = QAOperationEnvironment(
                root / "run",
                search_provider=_MockSearchProvider(),
                page_fetch_provider=_MockPageFetchProvider(),
                fetch_max_chars=60,
            )
            env.initialize_run(qa_path)
            result = env.run_action(
                {
                    "action_type": "fetch_page",
                    "url": "https://example.com/page",
                    "reasoning": "Inspect the page content for the relevant external context.",
                }
            )

        page = result["observation"]["data"]["page"]
        self.assertTrue(result["observation"]["ok"])
        self.assertEqual(page["page_id"], "fetched_page_0001")
        self.assertLessEqual(len(page["text"]), 60)

    def test_fetch_page_uses_compressed_text_when_compressor_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_qa_payload(str(image_path))), encoding="utf-8")
            compressor = _MockPageTextCompressor()

            env = QAOperationEnvironment(
                root / "run",
                search_provider=_MockSearchProvider(),
                page_fetch_provider=_MockPageFetchProvider(),
                page_text_compressor=compressor,
                fetch_max_chars=120,
            )
            env.initialize_run(qa_path, question_prefix="Prefix text")
            result = env.run_action(
                {
                    "action_type": "fetch_page",
                    "url": "https://example.com/page",
                    "reasoning": "Inspect the page content for the relevant external context.",
                }
            )

        page = result["observation"]["data"]["page"]
        self.assertTrue(result["observation"]["ok"])
        self.assertEqual(page["text"], "Compressed summary for https://example.com/page")
        self.assertEqual(page["compression"]["provider"], "mock-compressor")
        self.assertTrue(page["compression"]["applied"])
        self.assertEqual(
            compressor.calls,
            [
                {
                    "url": "https://example.com/page",
                    "target_chars": 120,
                    "task_question": "Prefix text\n\nQuestion text",
                    "action_type": "fetch_page",
                    "fetch_goal": "Inspect the page content for the relevant external context.",
                    "search_query": "",
                    "search_result_title": "",
                    "search_result_snippet": "",
                }
            ],
        )

    def test_fetch_page_compression_uses_task_and_result_context_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_qa_payload(str(image_path))), encoding="utf-8")
            compressor = _MockPageTextCompressor()

            env = QAOperationEnvironment(
                root / "run",
                search_provider=_MockSearchProvider(
                    results=[
                        SearchResult(
                            title="External context page",
                            url="https://example.com/off-policy",
                            snippet="useful external snippet",
                            source="mock",
                        )
                    ]
                ),
                page_fetch_provider=_MockPageFetchProvider(),
                page_text_compressor=compressor,
                search_result_count=1,
                fetch_max_chars=120,
            )
            env.initialize_run(qa_path, question_prefix="Prefix text")
            search_result = env.run_action(
                {
                    "action_type": "search",
                    "reasoning": "Need external context related to this figure.",
                    "query": "external context query",
                }
            )
            result_url = search_result["observation"]["data"]["results"][0]["url"]
            result = env.run_action(
                {
                    "action_type": "fetch_page",
                    "url": result_url,
                    "reasoning": "Read the external context page for the needed comparison details.",
                }
            )

        self.assertEqual(len(compressor.calls), 1)
        self.assertTrue(result["observation"]["ok"])
        self.assertEqual(compressor.calls[0]["task_question"], "Prefix text\n\nQuestion text")
        self.assertEqual(compressor.calls[0]["action_type"], "fetch_page")
        self.assertEqual(compressor.calls[0]["fetch_goal"], "Read the external context page for the needed comparison details.")
        self.assertEqual(compressor.calls[0]["search_query"], "")
        self.assertEqual(compressor.calls[0]["search_result_title"], "")
        self.assertEqual(compressor.calls[0]["search_result_snippet"], "")

    def test_fetch_page_keeps_original_text_when_compression_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_qa_payload(str(image_path))), encoding="utf-8")

            env = QAOperationEnvironment(
                root / "run",
                search_provider=_MockSearchProvider(),
                page_fetch_provider=_MockPageFetchProvider(),
                page_text_compressor=_MockPageTextCompressor(fail=True),
                fetch_max_chars=120,
            )
            env.initialize_run(qa_path)
            result = env.run_action(
                {
                    "action_type": "fetch_page",
                    "url": "https://example.com/page",
                    "reasoning": "Inspect the page content for the relevant external context.",
                }
            )

        page = result["observation"]["data"]["page"]
        self.assertTrue(result["observation"]["ok"])
        self.assertIn("Fetched https://example.com/page", page["text"])
        self.assertFalse(page["compression"]["applied"])
        self.assertEqual(page["compression"]["error_code"], "compression_failed")

    def test_fetch_page_requires_reasoning(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_qa_payload(str(image_path))), encoding="utf-8")

            env = QAOperationEnvironment(root / "run", search_provider=_MockSearchProvider())
            env.initialize_run(qa_path)
            result = env.run_action({"action_type": "fetch_page", "url": "https://example.com/page"})

        self.assertFalse(result["observation"]["ok"])
        self.assertEqual(result["observation"]["error_code"], "invalid_action")

    def test_replay_and_finalize_tolerate_legacy_state_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            run_dir = root / "run"
            run_dir.mkdir(parents=True)
            image_path = root / "figure.png"
            Image.new("RGB", (100, 100), "white").save(image_path)
            qa_path = root / "multihop_qa_output.json"
            qa_path.write_text(json.dumps(_qa_payload(str(image_path))), encoding="utf-8")

            env = QAOperationEnvironment(run_dir, search_provider=_MockSearchProvider())
            env.initialize_run(qa_path)

            legacy_state = json.loads((run_dir / "agent_state.json").read_text(encoding="utf-8"))
            legacy_state["latest_fetched_pages"] = [{"page_id": "legacy_page_0001"}]
            legacy_state["search_history"] = [
                {
                    "query": "legacy query",
                    "result_ids": ["search_result_0001"],
                    "fetched_page_ids": ["legacy_page_0001"],
                    "fetched_pages": [{"page_id": "legacy_page_0001"}],
                }
            ]
            (run_dir / "agent_state.json").write_text(json.dumps(legacy_state, ensure_ascii=False, indent=2), encoding="utf-8")

            replay = env.replay()
            finalized = env.finalize_run(model_turn_count=1)

        self.assertEqual(replay["state"]["search_history"][0]["query"], "legacy query")
        self.assertNotIn("latest_fetched_pages", replay["state"])
        self.assertEqual(finalized["model_turn_count"], 1)
