from __future__ import annotations

import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

from scimmr.inference.core.runner import (
    LLMResponseFormatError,
    OpenAICompatibleClient,
    ProgressLogger,
    RESEARCH_LINES_QUESTION_PREFIX,
    _action_tools,
    _agentic_user_content,
    _agentic_user_prompt_log_content,
    _apply_image_caption_update,
    _available_images_text,
    _build_agent_system_prompt,
    _build_observation_history_text,
    _direct_evidence_hint_text,
    _final_answer_expectation,
    _initial_image_inventory,
    _inventory_by_name,
    _observation_for_model,
    _public_name_for_alias,
    _runner_update_image_caption_result,
    _task_context,
    _task_reference_rows,
    _user_content,
    _visible_action_to_internal,
    run_batch,
    run_agentic_answer,
    run_direct_answer,
)
from scimmr.inference.core.token_usage import empty_token_usage_summary


@dataclass
class _Task:
    reference_nodes: dict
    selected_reference_ids: list[str] | None = None
    task_id: str = "paper-1:candidate_01"
    candidate_id: str = "candidate_01"
    article_id: str = "paper-1"
    question: str = "Question text"
    question_prefix: str = ""


class RunnerTests(unittest.TestCase):
    def test_user_content_interleaves_labels_and_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            figure_path = root / "figure.png"
            table_path = root / "table.png"
            from PIL import Image

            Image.new("RGB", (16, 16), "white").save(figure_path)
            Image.new("RGB", (16, 16), "white").save(table_path)
            task = _Task(
                reference_nodes={
                    "image_1": {"type": "figure_ref", "media_path": str(figure_path), "caption_text": "Figure 1"},
                    "table_1": {"type": "table_ref", "media_path": str(table_path), "caption_text": "Table 1"},
                },
                selected_reference_ids=["image_1", "table_1"],
            )
            task.base_dir = str(root)

            content = _user_content(task)

        self.assertEqual(content[0]["type"], "text")
        self.assertIn("Question:", content[0]["text"])
        self.assertEqual(content[1]["type"], "text")
        self.assertEqual(content[1]["text"], "Figure 1:")
        self.assertEqual(content[2]["type"], "image_url")
        self.assertEqual(content[3]["type"], "text")
        self.assertEqual(content[3]["text"], "Table 1:")
        self.assertEqual(content[4]["type"], "image_url")

    def test_user_content_caption_mode_uses_only_source_captions(self) -> None:
        task = _Task(
            reference_nodes={
                "image_1": {
                    "type": "figure_ref",
                    "caption_text": "Figure 4. Complete figure caption with panel details.",
                },
                "table_1": {
                    "type": "table_ref",
                    "attributes": {"caption_text": "Table 2. Complete table caption."},
                },
            },
            selected_reference_ids=["image_1", "table_1"],
        )

        content = _user_content(task, direct_input_mode="caption")

        self.assertTrue(all(part["type"] == "text" for part in content))
        self.assertNotIn("image_url", json.dumps(content))
        self.assertIn("No figure or table pixels are provided", content[0]["text"])
        self.assertIn("not model-generated image descriptions", content[0]["text"])
        self.assertIn("Do not claim to have inspected the images", content[0]["text"])
        self.assertEqual(
            content[1]["text"],
            "Figure 1 caption from the source paper:\nFigure 4. Complete figure caption with panel details.",
        )
        self.assertEqual(
            content[2]["text"],
            "Table 1 caption from the source paper:\nTable 2. Complete table caption.",
        )

    def test_user_content_caption_mode_rejects_missing_caption(self) -> None:
        task = _Task(
            reference_nodes={"image_1": {"type": "figure_ref"}},
            selected_reference_ids=["image_1"],
        )

        with self.assertRaisesRegex(ValueError, r"missing caption_text for Figure 1 \(image_1\)"):
            _user_content(task, direct_input_mode="caption")

    def test_public_image_inventory_uses_figure_table_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            figure_path = root / "figure.png"
            table_path = root / "table.png"
            from PIL import Image

            Image.new("RGB", (16, 16), "white").save(figure_path)
            Image.new("RGB", (16, 16), "white").save(table_path)
            task = _Task(
                reference_nodes={
                    "image_1": {"type": "figure_ref", "media_path": str(figure_path), "caption_text": "Figure 1"},
                    "table_1": {"type": "table_ref", "media_path": str(table_path), "caption_text": "Table 1"},
                },
                selected_reference_ids=["image_1", "table_1"],
            )
            task.base_dir = str(root)

            inventory = _initial_image_inventory(task)
            text = _available_images_text(inventory)

        self.assertEqual([item["image_name"] for item in inventory], ["figure1", "table1"])
        self.assertIn("- figure1: original Figure 1", text)
        self.assertIn("- table1: original Table 1", text)
        self.assertNotIn("image_1", text)
        self.assertNotIn("table_1", text)
        self.assertNotIn(str(root), text)

    def test_public_name_for_alias_skips_non_figure_table(self) -> None:
        alias = {
            "ref_id": "ref_x",
            "task_label": "Reference",
            "paper_label": "Reference",
            "reference_type": "text_ref",
        }
        self.assertEqual(_public_name_for_alias(alias), "reference")
        by_name = _inventory_by_name([{"image_name": "figure1", "kind": "original"}])
        self.assertIn("figure1", by_name)

    def test_agentic_user_content_lists_images_without_initial_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            figure_path = root / "figure.png"
            from PIL import Image

            Image.new("RGB", (16, 16), "white").save(figure_path)
            task = _Task(
                reference_nodes={
                    "image_1": {"type": "figure_ref", "media_path": str(figure_path), "caption_text": "Figure 1"}
                },
                selected_reference_ids=["image_1"],
            )
            task.base_dir = str(root)
            inventory = _initial_image_inventory(task)

            content = _agentic_user_content(task, image_inventory=inventory)
            log_content = _agentic_user_prompt_log_content(task, image_inventory=inventory)

        self.assertEqual(content[0]["type"], "text")
        self.assertIn("Available images:", content[0]["text"])
        self.assertIn("- figure1: original Figure 1", content[0]["text"])
        self.assertEqual([part["type"] for part in content], ["text"])

        self.assertEqual(log_content[0]["type"], "text")
        self.assertIn("Available images:", log_content[0]["text"])
        self.assertEqual([part["type"] for part in log_content], ["text"])

    def test_agentic_user_content_attaches_one_turn_images_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            figure_path = root / "figure.png"
            from PIL import Image

            Image.new("RGB", (16, 16), "white").save(figure_path)
            task = _Task(
                reference_nodes={
                    "image_1": {"type": "figure_ref", "media_path": str(figure_path), "caption_text": "Figure 1"}
                },
                selected_reference_ids=["image_1"],
            )
            task.base_dir = str(root)
            inventory = _initial_image_inventory(task)
            one_turn = [("figure1", figure_path)]

            content = _agentic_user_content(
                task, image_inventory=inventory, one_turn_image_entries=one_turn
            )
            log_content = _agentic_user_prompt_log_content(
                task, image_inventory=inventory, one_turn_image_entries=one_turn
            )

        types = [part["type"] for part in content]
        self.assertEqual(types, ["text", "text", "image_url"])
        self.assertEqual(content[1]["text"], "figure1:")
        log_types = [part["type"] for part in log_content]
        self.assertEqual(log_types, ["text", "text", "image_path"])
        self.assertEqual(log_content[2]["path"], str(figure_path))

    def test_agentic_user_content_inline_mode_attaches_available_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            figure_path = root / "figure.png"
            crop_path = root / "crop.png"
            from PIL import Image

            Image.new("RGB", (16, 16), "white").save(figure_path)
            Image.new("RGB", (8, 8), "white").save(crop_path)
            task = _Task(
                reference_nodes={
                    "image_1": {"type": "figure_ref", "media_path": str(figure_path), "caption_text": "Figure 1"}
                },
                selected_reference_ids=["image_1"],
            )
            task.base_dir = str(root)
            inventory = _initial_image_inventory(task)
            inventory.append(
                {
                    "image_name": "figure1_crop1",
                    "kind": "crop",
                    "reference_type": "",
                    "reference_number": 0,
                    "task_label": "figure1_crop1",
                    "paper_label": "figure1_crop1",
                    "ref_id": "",
                    "path": crop_path,
                    "parent_image_name": "figure1",
                    "bbox": [0.0, 0.0, 0.5, 0.5],
                }
            )

            content = _agentic_user_content(
                task,
                image_inventory=inventory,
                agent_image_mode="inline",
            )
            log_content = _agentic_user_prompt_log_content(
                task,
                image_inventory=inventory,
                agent_image_mode="inline",
            )

        self.assertEqual([part["type"] for part in content], ["text", "text", "image_url", "text", "image_url"])
        self.assertEqual(content[1]["text"], "figure1:")
        self.assertEqual(content[3]["text"], "figure1_crop1:")
        self.assertEqual([part["type"] for part in log_content], ["text", "text", "image_path", "text", "image_path"])
        self.assertEqual(log_content[2]["path"], str(figure_path))
        self.assertEqual(log_content[4]["path"], str(crop_path))

    def test_available_images_text_includes_updated_caption(self) -> None:
        inventory = [{"image_name": "figure1", "kind": "original", "task_label": "Figure 1"}]

        changed = _apply_image_caption_update(
            inventory,
            image_name="figure1",
            caption="Panel A rises while panel B falls.",
        )
        text = _available_images_text(inventory)

        self.assertTrue(changed)
        self.assertIn("caption: Panel A rises while panel B falls.", text)

    def test_runner_update_image_caption_result_updates_inventory_without_env_action(self) -> None:
        inventory = [{"image_name": "figure1", "kind": "original", "task_label": "Figure 1"}]

        observation = _runner_update_image_caption_result(
            {
                "action_type": "update_image_caption",
                "image_name": "figure1",
                "caption": "The figure compares two methods.",
            },
            inventory,
        )

        self.assertTrue(observation["ok"])
        self.assertEqual(observation["action_type"], "update_image_caption")
        self.assertEqual(inventory[0]["caption"], "The figure compares two methods.")

    def test_action_tools_can_toggle_fetch_image_and_caption_tool(self) -> None:
        default_names = [tool["function"]["name"] for tool in _action_tools()]
        inline_names = [
            tool["function"]["name"]
            for tool in _action_tools(include_fetch_image=False, include_caption_tool=False)
        ]
        caption_names = [
            tool["function"]["name"]
            for tool in _action_tools(include_fetch_image=True, include_caption_tool=True)
        ]

        self.assertIn("fetch_image", default_names)
        self.assertNotIn("update_image_caption", default_names)
        self.assertNotIn("fetch_image", inline_names)
        self.assertNotIn("update_image_caption", inline_names)
        self.assertIn("fetch_image", caption_names)
        self.assertIn("update_image_caption", caption_names)

    def test_crop_only_action_tools_expose_only_crop_and_finish(self) -> None:
        names = [
            tool["function"]["name"]
            for tool in _action_tools(
                include_fetch_image=True,
                include_caption_tool=True,
                agent_image_mode="inline",
                agent_tool_profile="crop-only",
            )
        ]

        self.assertEqual(names, ["crop_image", "finish"])

    def test_agent_system_prompts_align_image_mode_and_caption_tool_policy(self) -> None:
        tool_prompt = _build_agent_system_prompt(
            agent_mode="tool-only",
            research_lines_enabled=True,
            agent_image_mode="tool",
            enable_caption_tool=True,
        )
        react_prompt = _build_agent_system_prompt(
            agent_mode="react-json",
            research_lines_enabled=True,
            agent_image_mode="tool",
            enable_caption_tool=True,
        )
        inline_prompt = _build_agent_system_prompt(
            agent_mode="tool-only",
            research_lines_enabled=True,
            agent_image_mode="inline",
            enable_caption_tool=False,
        )

        self.assertIn("update_image_caption", tool_prompt)
        self.assertIn("update_image_caption", react_prompt)
        self.assertIn("Images are attached directly", inline_prompt)
        self.assertNotIn("fetch_image", inline_prompt)

    def test_crop_only_prompt_aligns_available_actions(self) -> None:
        prompt = _build_agent_system_prompt(
            agent_mode="tool-only",
            research_lines_enabled=True,
            agent_image_mode="inline",
            agent_tool_profile="crop-only",
        )
        react_prompt = _build_agent_system_prompt(
            agent_mode="react-json",
            research_lines_enabled=True,
            agent_image_mode="inline",
            agent_tool_profile="crop-only",
        )

        for text in (prompt, react_prompt):
            self.assertIn("crop-only scientific figure/table QA agent", text)
            self.assertIn("Images are attached directly", text)
            self.assertIn("crop_image", text)
            self.assertIn("finish", text)
            self.assertIn("Use only the attached figure/table pixels, crop observations, and the user question", text)
            self.assertIn("Crop only original figure/table images, not crop outputs", text)
            self.assertNotIn("search", text.lower())
            self.assertNotIn("fetch", text.lower())
            self.assertNotIn("external context", text.lower())
            self.assertNotIn("Search returns only a list", text)
            self.assertNotIn("Fetch the text of a specific URL", text)
            self.assertNotIn('"action_type":"search"', text)
            self.assertNotIn('"action_type":"fetch_page"', text)
            self.assertNotIn('"action_type":"fetch_image"', text)
        self.assertIn('"action":{"action_type":"crop_image"', react_prompt)
        self.assertIn('"decision":"finish"', react_prompt)

    def test_crop_only_prompt_requires_inline_images(self) -> None:
        with self.assertRaisesRegex(ValueError, "crop-only.*inline"):
            _build_agent_system_prompt(
                agent_mode="tool-only",
                research_lines_enabled=True,
                agent_image_mode="tool",
                agent_tool_profile="crop-only",
            )

    def test_chat_uses_backend_default_temperature(self) -> None:
        client = OpenAICompatibleClient(base_url="http://example.test/v1", api_key="EMPTY", model="fake-model")
        response = Mock()
        response.json.return_value = {"choices": [{"message": {"content": "answer"}}], "usage": {}}
        with patch.object(client, "_post_chat", return_value=response) as post_mock:
            answer = client.chat([{"role": "user", "content": "hi"}], max_tokens=123)

        self.assertEqual(answer, "answer")
        payload = post_mock.call_args.args[0]
        self.assertNotIn("temperature", payload)
        self.assertEqual(payload["max_tokens"], 123)

    def test_chat_action_retries_with_auto_tool_choice_when_required_is_incompatible(self) -> None:
        client = OpenAICompatibleClient(base_url="http://example.test/v1", api_key="EMPTY", model="fake-model")
        request = httpx.Request("POST", "http://example.test/v1/chat/completions")
        error_response = httpx.Response(
            400,
            request=request,
            json={"error": {"message": "tool_choice 'required' is incompatible with thinking enabled"}},
        )
        success_response = Mock()
        success_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "search",
                                    "arguments": "{\"query\":\"qwen3.6-plus\"}",
                                }
                            }
                        ]
                    }
                }
            ],
            "usage": {},
        }
        with patch.object(
            client,
            "_post_chat",
            side_effect=[
                httpx.HTTPStatusError("bad request", request=request, response=error_response),
                success_response,
            ],
        ) as post_mock:
            action = client.chat_action(
                [{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}],
            )

        self.assertEqual(action["action_type"], "search")
        self.assertEqual(action["query"], "qwen3.6-plus")
        first_payload = post_mock.call_args_list[0].args[0]
        second_payload = post_mock.call_args_list[1].args[0]
        self.assertEqual(first_payload["tool_choice"], "required")
        self.assertEqual(second_payload["tool_choice"], "auto")
        self.assertNotIn("temperature", first_payload)
        self.assertNotIn("temperature", second_payload)

    def test_chat_action_rejects_empty_tool_arguments(self) -> None:
        client = OpenAICompatibleClient(base_url="http://example.test/v1", api_key="EMPTY", model="fake-model")
        response = Mock()
        response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "finish",
                                    "arguments": "",
                                }
                            }
                        ]
                    }
                }
            ],
            "usage": {},
        }
        with patch.object(client, "_post_chat", return_value=response):
            with self.assertRaisesRegex(LLMResponseFormatError, "empty arguments") as ctx:
                client.chat_action(
                    [{"role": "user", "content": "hi"}],
                    tools=[
                        {
                            "type": "function",
                            "function": {"name": "finish", "parameters": {"type": "object"}},
                        }
                    ],
                )
        self.assertEqual(ctx.exception.raw_response, response.json.return_value)

    def test_messages_base_url_is_normalized_to_chat_completions(self) -> None:
        client = OpenAICompatibleClient(
            base_url="http://example.test/v1/messages",
            api_key="proxy-key",
            model="claude-opus-4-1",
        )

        self.assertEqual(client._chat_completions_url(), "http://example.test/v1/chat/completions")

    def test_chat_action_uses_openai_payload_even_if_base_url_looks_like_messages(self) -> None:
        client = OpenAICompatibleClient(
            base_url="http://example.test/v1/messages",
            api_key="proxy-key",
            model="claude-opus-4-1",
        )
        response = Mock()
        response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "finish",
                                    "arguments": "{\"text\":\"done\"}",
                                }
                            }
                        ]
                    }
                }
            ],
            "usage": {},
        }
        with patch.object(client, "_post_chat", return_value=response) as post_mock:
            action = client.chat_action(
                [{"role": "user", "content": "hi"}],
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "finish",
                            "description": "submit answer",
                            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}},
                        },
                    }
                ],
                max_tokens=77,
            )

        self.assertEqual(action["action_type"], "finish")
        self.assertEqual(action["text"], "done")
        payload = post_mock.call_args.args[0]
        self.assertEqual(payload["tool_choice"], "required")
        self.assertEqual(payload["tools"][0]["function"]["name"], "finish")

    def test_run_direct_answer_returns_token_usage(self) -> None:
        client = Mock(spec=OpenAICompatibleClient)
        client.chat.return_value = "answer"
        task = _Task(reference_nodes={})

        with patch("scimmr.inference.core.runner.summarize_token_usage", return_value={"total": {"total_tokens": 7}}):
            result = run_direct_answer(client, task)

        self.assertEqual(result["answer"], "answer")
        self.assertEqual(result["token_usage"]["total"]["total_tokens"], 7)

    def test_run_direct_answer_extracts_public_reasoning_trace(self) -> None:
        client = Mock(spec=OpenAICompatibleClient)
        client.chat.return_value = "answer"
        client.last_model_response_record = {
            "mode": "chat",
            "raw_response": {
                "choices": [
                    {
                        "message": {
                            "content": "answer",
                            "reasoning_content": "visible reasoning content",
                            "reasoning": "visible reasoning",
                        }
                    }
                ],
                "usage": {
                    "completion_tokens_details": {
                        "reasoning_tokens": 321,
                    }
                },
            },
        }
        task = _Task(reference_nodes={})

        with patch("scimmr.inference.core.runner.summarize_token_usage", return_value=empty_token_usage_summary()):
            result = run_direct_answer(client, task)

        self.assertEqual(result["answer"], "answer")
        self.assertEqual(
            result["direct_reasoning_trace"]["readable_fields"],
            {
                "reasoning_content": "visible reasoning content",
                "reasoning": "visible reasoning",
            },
        )
        self.assertTrue(result["direct_reasoning_trace"]["has_readable_reasoning"])
        self.assertEqual(result["direct_reasoning_trace"]["reasoning_tokens"], 321)
        self.assertIn("raw_response", result["direct_raw_model_response"])

    def test_run_direct_answer_can_include_evidence_hint(self) -> None:
        client = Mock(spec=OpenAICompatibleClient)
        client.chat.return_value = "answer"
        task = _Task(reference_nodes={"image_1": {"type": "figure_ref"}}, selected_reference_ids=["image_1"])
        task.base_dir = "."
        task.evidence_steps = [
            SimpleNamespace(
                step_id=1,
                derived_node_id="graph_evidence_1",
                derived_statement="The main bar is taller for the treated group.",
                source_reference_ids=["image_1"],
            )
        ]

        with patch("scimmr.inference.core.runner.summarize_token_usage", return_value=empty_token_usage_summary()):
            run_direct_answer(client, task, direct_evidence_mode="hint")

        user_content = client.chat.call_args.args[0][1]["content"]
        self.assertIn("Evidence 1 (Figure 1): The main bar is taller for the treated group.", user_content[0]["text"])

    def test_run_direct_answer_caption_mode_uses_caption_system_prompt(self) -> None:
        client = Mock(spec=OpenAICompatibleClient)
        client.chat.return_value = "answer"
        task = _Task(
            reference_nodes={
                "image_1": {"type": "figure_ref", "caption_text": "Figure 1. Caption text."}
            },
            selected_reference_ids=["image_1"],
        )

        with patch("scimmr.inference.core.runner.summarize_token_usage", return_value=empty_token_usage_summary()):
            run_direct_answer(client, task, direct_input_mode="caption")

        messages = client.chat.call_args.args[0]
        self.assertIn("No figure or table pixels are available", messages[0]["content"])
        self.assertIn("source-paper captions", messages[0]["content"])
        self.assertTrue(all(part["type"] == "text" for part in messages[1]["content"]))

    def test_run_agentic_answer_model_turn_limit_controls_loop(self) -> None:
        """max_agent_turns 控制模型轮数，包括失败动作。submit_final_answer 成功后立即 completed。"""
        class _FakeEnv:
            TRAJECTORY_FILE = "trajectory.jsonl"

            def __init__(self, run_dir: Path, **_: object) -> None:
                self.run_dir = Path(run_dir)
                self.task = _Task(reference_nodes={}, question="Q")
                self.state = {
                    "status": "in_progress",
                    "turn_index": 0,
                    "model_turn_count": 0,
                    "env_action_count": 0,
                    "successful_env_action_count": 0,
                    "failed_env_action_count": 0,
                    "invalid_model_output_count": 0,
                    "invalid_visible_action_count": 0,
                    "max_successful_env_actions": None,
                    "final_answer": None,
                }

            def initialize_run(
                self,
                qa_json: Path,
                *,
                question_prefix: str = "",
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                self.state["max_successful_env_actions"] = max_successful_env_actions
                return {"run_dir": str(self.run_dir), "task": {}, "state": dict(self.state)}

            def _read_task(self) -> _Task:
                return self.task

            def _read_state(self) -> SimpleNamespace:
                return SimpleNamespace(**self.state)

            def run_action(self, payload: dict[str, object]) -> dict[str, object]:
                self.state["env_action_count"] += 1
                self.state["turn_index"] = self.state["env_action_count"]
                if payload.get("action_type") == "submit_final_answer":
                    self.state["successful_env_action_count"] += 1
                    self.state["status"] = "completed"
                    self.state["final_answer"] = {"text": payload.get("text")}
                    observation = {"ok": True, "action_type": "submit_final_answer", "message": "final answer submitted", "data": {"text": payload.get("text")}}
                elif self.state["env_action_count"] in {1, 3}:
                    self.state["failed_env_action_count"] += 1
                    observation = {"ok": False, "action_type": str(payload.get("action_type") or ""), "message": "failed", "data": {}, "error_code": "mock_failed"}
                else:
                    self.state["successful_env_action_count"] += 1
                    observation = {"ok": True, "action_type": str(payload.get("action_type") or ""), "message": "ok", "data": {}}
                return {"observation": observation, "state": dict(self.state)}

            def finalize_run(
                self,
                *,
                model_turn_count: int | None = None,
                invalid_model_output_count: int | None = None,
                invalid_visible_action_count: int | None = None,
                status: str | None = None,
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                if model_turn_count is not None:
                    self.state["model_turn_count"] = model_turn_count
                if invalid_model_output_count is not None:
                    self.state["invalid_model_output_count"] = invalid_model_output_count
                if invalid_visible_action_count is not None:
                    self.state["invalid_visible_action_count"] = invalid_visible_action_count
                if max_successful_env_actions is not None:
                    self.state["max_successful_env_actions"] = max_successful_env_actions
                if status and self.state["status"] != "completed":
                    self.state["status"] = status
                return dict(self.state)

            def replay(self) -> dict[str, object]:
                return {"run_dir": str(self.run_dir), "state": dict(self.state), "trajectory": [], "summary": {}}

        client = Mock(spec=OpenAICompatibleClient)
        client.chat_action.side_effect = [
            {"action_type": "search", "query": "q1"},
            {"action_type": "search", "query": "q2"},
            {"action_type": "search", "query": "q3"},
            {"action_type": "finish", "text": "done"},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            qa_json = Path(tmpdir) / "qa.json"
            qa_json.write_text("{}", encoding="utf-8")
            run_dir = Path(tmpdir) / "run"
            with (
                patch("scimmr.inference.core.runner.QAOperationEnvironment", _FakeEnv),
                patch("scimmr.inference.core.runner.default_page_text_compressor", return_value=None),
                patch("scimmr.inference.core.runner.load_trajectory", return_value=[]),
            ):
                result = run_agentic_answer(
                    client,
                    qa_json=qa_json,
                    run_dir=run_dir,
                    max_agent_turns=50,
                    search_result_count=10,
                    fetch_max_chars=8000,
                    agent_mode="tool-only",
                )

        self.assertEqual(client.chat_action.call_count, 4)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["model_turn_count"], 4)
        self.assertEqual(result["env_action_count"], 4)
        self.assertEqual(result["successful_env_action_count"], 2)
        self.assertEqual(result["failed_env_action_count"], 2)
        self.assertEqual(result["final_answer"]["text"], "done")

    def test_run_agentic_answer_logs_raw_tool_and_text_failures(self) -> None:
        class _FakeEnv:
            TRAJECTORY_FILE = "trajectory.jsonl"

            def __init__(self, run_dir: Path, **_: object) -> None:
                self.run_dir = Path(run_dir)
                self.task = _Task(reference_nodes={}, question="Q")
                self.state = {
                    "status": "in_progress",
                    "turn_index": 0,
                    "model_turn_count": 0,
                    "env_action_count": 0,
                    "successful_env_action_count": 0,
                    "failed_env_action_count": 0,
                    "invalid_model_output_count": 0,
                    "invalid_visible_action_count": 0,
                    "max_successful_env_actions": None,
                    "final_answer": None,
                }

            def initialize_run(
                self,
                qa_json: Path,
                *,
                question_prefix: str = "",
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                self.state["max_successful_env_actions"] = max_successful_env_actions
                return {"run_dir": str(self.run_dir), "task": {}, "state": dict(self.state)}

            def _read_task(self) -> _Task:
                return self.task

            def _read_state(self) -> SimpleNamespace:
                return SimpleNamespace(**self.state)

            def run_action(self, payload: dict[str, object]) -> dict[str, object]:
                self.state["env_action_count"] += 1
                self.state["turn_index"] = self.state["env_action_count"]
                self.state["successful_env_action_count"] += 1
                self.state["status"] = "completed"
                self.state["final_answer"] = {"text": payload.get("text")}
                observation = {
                    "ok": True,
                    "action_type": "submit_final_answer",
                    "message": "final answer submitted",
                    "data": {"text": payload.get("text")},
                }
                return {"observation": observation, "state": dict(self.state)}

            def finalize_run(
                self,
                *,
                model_turn_count: int | None = None,
                invalid_model_output_count: int | None = None,
                invalid_visible_action_count: int | None = None,
                status: str | None = None,
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                if model_turn_count is not None:
                    self.state["model_turn_count"] = model_turn_count
                if invalid_model_output_count is not None:
                    self.state["invalid_model_output_count"] = invalid_model_output_count
                if invalid_visible_action_count is not None:
                    self.state["invalid_visible_action_count"] = invalid_visible_action_count
                if max_successful_env_actions is not None:
                    self.state["max_successful_env_actions"] = max_successful_env_actions
                if status and self.state["status"] != "completed":
                    self.state["status"] = status
                return dict(self.state)

            def replay(self) -> dict[str, object]:
                return {"run_dir": str(self.run_dir), "state": dict(self.state), "trajectory": [], "summary": {}}

        raw_tool = {"choices": [{"message": {"tool_calls": [{"function": {"name": "crop_image", "arguments": ""}}]}}]}
        raw_text = {"choices": [{"message": {"content": "not valid json"}}]}
        raw_finish = {"choices": [{"message": {"tool_calls": [{"function": {"name": "finish", "arguments": "{\"text\":\"done\"}"}}]}}]}
        client = Mock(spec=OpenAICompatibleClient)
        client.last_model_response_record = None

        def _chat_action(*args: object, **kwargs: object) -> dict[str, str]:
            if not getattr(_chat_action, "called", False):
                _chat_action.called = True
                client.last_model_response_record = {"mode": "chat_action", "raw_response": raw_tool}
                raise LLMResponseFormatError("tool call crop_image returned empty arguments", raw_response=raw_tool)
            client.last_model_response_record = {"mode": "chat_action", "raw_response": raw_finish}
            return {"action_type": "finish", "text": "done"}

        def _chat(*args: object, **kwargs: object) -> str:
            client.last_model_response_record = {"mode": "chat", "raw_response": raw_text}
            return "not valid json"

        client.chat_action.side_effect = _chat_action
        client.chat.side_effect = _chat

        with tempfile.TemporaryDirectory() as tmpdir:
            qa_json = Path(tmpdir) / "qa.json"
            qa_json.write_text("{}", encoding="utf-8")
            run_dir = Path(tmpdir) / "run"
            with (
                patch("scimmr.inference.core.runner.QAOperationEnvironment", _FakeEnv),
                patch("scimmr.inference.core.runner.default_page_text_compressor", return_value=None),
                patch("scimmr.inference.core.runner.load_trajectory", return_value=[]),
            ):
                result = run_agentic_answer(
                    client,
                    qa_json=qa_json,
                    run_dir=run_dir,
                    max_agent_turns=50,
                    search_result_count=10,
                    fetch_max_chars=8000,
                    agent_mode="tool-only",
                )
            trajectory_rows = [
                json.loads(line)
                for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            trajectory_json_rows = json.loads((run_dir / "trajectory.json").read_text(encoding="utf-8"))

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["invalid_model_output_count"], 1)
        self.assertEqual(result["observations"][0]["raw"]["tool_response"], raw_tool)
        self.assertEqual(result["observations"][0]["raw"]["text_response"], "not valid json")
        self.assertEqual(client.chat.call_args.kwargs["max_tokens"], 8192)
        self.assertEqual(result["trajectory_path"], str(run_dir / "trajectory.jsonl"))
        self.assertEqual(result["trajectory_json_path"], str(run_dir / "trajectory.json"))
        self.assertEqual(trajectory_rows[1]["primary_model_response"]["raw_response"], raw_tool)
        self.assertEqual(trajectory_rows[1]["fallback_model_response"]["raw_response"], raw_text)
        self.assertEqual(trajectory_rows[2]["primary_model_response"]["raw_response"], raw_finish)
        self.assertEqual(trajectory_json_rows, trajectory_rows)

    def test_run_agentic_answer_writes_prompt_init_into_trajectory(self) -> None:
        class _FakeEnv:
            TRAJECTORY_FILE = "trajectory.jsonl"

            def __init__(self, run_dir: Path, **_: object) -> None:
                self.run_dir = Path(run_dir)
                self.task = _Task(reference_nodes={}, question="Q")
                self.state = {
                    "status": "in_progress",
                    "turn_index": 0,
                    "model_turn_count": 0,
                    "env_action_count": 0,
                    "successful_env_action_count": 0,
                    "failed_env_action_count": 0,
                    "invalid_model_output_count": 0,
                    "invalid_visible_action_count": 0,
                    "max_successful_env_actions": None,
                    "final_answer": None,
                }

            def initialize_run(
                self,
                qa_json: Path,
                *,
                question_prefix: str = "",
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                self.state["max_successful_env_actions"] = max_successful_env_actions
                return {"run_dir": str(self.run_dir), "task": {}, "state": dict(self.state)}

            def _read_task(self) -> _Task:
                return self.task

            def _read_state(self) -> SimpleNamespace:
                return SimpleNamespace(**self.state)

            def run_action(self, payload: dict[str, object]) -> dict[str, object]:
                self.state["env_action_count"] += 1
                self.state["turn_index"] = self.state["env_action_count"]
                self.state["successful_env_action_count"] += 1
                self.state["status"] = "completed"
                self.state["final_answer"] = {"text": payload.get("text")}
                observation = {
                    "ok": True,
                    "action_type": "submit_final_answer",
                    "message": "final answer submitted",
                    "data": {"text": payload.get("text")},
                }
                return {"observation": observation, "state": dict(self.state)}

            def finalize_run(
                self,
                *,
                model_turn_count: int | None = None,
                invalid_model_output_count: int | None = None,
                invalid_visible_action_count: int | None = None,
                status: str | None = None,
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                if model_turn_count is not None:
                    self.state["model_turn_count"] = model_turn_count
                if invalid_model_output_count is not None:
                    self.state["invalid_model_output_count"] = invalid_model_output_count
                if invalid_visible_action_count is not None:
                    self.state["invalid_visible_action_count"] = invalid_visible_action_count
                if max_successful_env_actions is not None:
                    self.state["max_successful_env_actions"] = max_successful_env_actions
                if status and self.state["status"] != "completed":
                    self.state["status"] = status
                return dict(self.state)

            def replay(self) -> dict[str, object]:
                return {"run_dir": str(self.run_dir), "state": dict(self.state), "trajectory": [], "summary": {}}

        client = Mock(spec=OpenAICompatibleClient)
        client.chat_action.return_value = {"action_type": "finish", "text": "done"}

        with tempfile.TemporaryDirectory() as tmpdir:
            qa_json = Path(tmpdir) / "qa.json"
            qa_json.write_text("{}", encoding="utf-8")
            run_dir = Path(tmpdir) / "run"
            with (
                patch("scimmr.inference.core.runner.QAOperationEnvironment", _FakeEnv),
                patch("scimmr.inference.core.runner.default_page_text_compressor", return_value=None),
                patch("scimmr.inference.core.runner.load_trajectory", return_value=[]),
            ):
                result = run_agentic_answer(
                    client,
                    qa_json=qa_json,
                    run_dir=run_dir,
                    max_agent_turns=50,
                    search_result_count=10,
                    fetch_max_chars=8000,
                    agent_mode="tool-only",
                )

            trajectory_rows = [
                json.loads(line)
                for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        self.assertEqual(result["trajectory_path"], str(run_dir / "trajectory.jsonl"))
        self.assertEqual(trajectory_rows[0]["event_type"], "prompt_init")
        self.assertIn("Research-oriented task policy", trajectory_rows[0]["system_prompt"])
        user_text = trajectory_rows[0]["user_prompt"][0]["text"]
        self.assertIn("Answer the question using the provided figures/tables.", user_text)
        self.assertIn("Question:\nQ", user_text)
        self.assertEqual(trajectory_rows[0]["user_prompt"][0]["type"], "text")

    def test_run_agentic_answer_program_submits_react_finish(self) -> None:
        class _FakeEnv:
            TRAJECTORY_FILE = "trajectory.jsonl"
            instances: list["_FakeEnv"] = []

            def __init__(self, run_dir: Path, **_: object) -> None:
                self.run_dir = Path(run_dir)
                self.task = _Task(reference_nodes={}, question="Q")
                self.actions: list[dict[str, object]] = []
                self.state = {
                    "status": "in_progress",
                    "turn_index": 0,
                    "model_turn_count": 0,
                    "env_action_count": 0,
                    "successful_env_action_count": 0,
                    "failed_env_action_count": 0,
                    "invalid_model_output_count": 0,
                    "invalid_visible_action_count": 0,
                    "max_successful_env_actions": None,
                    "final_answer": None,
                }
                self.instances.append(self)

            def initialize_run(
                self,
                qa_json: Path,
                *,
                question_prefix: str = "",
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                self.state["max_successful_env_actions"] = max_successful_env_actions
                return {"run_dir": str(self.run_dir), "task": {}, "state": dict(self.state)}

            def _read_task(self) -> _Task:
                return self.task

            def _read_state(self) -> SimpleNamespace:
                return SimpleNamespace(**self.state)

            def run_action(self, payload: dict[str, object]) -> dict[str, object]:
                self.actions.append(dict(payload))
                self.state["env_action_count"] += 1
                self.state["turn_index"] = self.state["env_action_count"]
                self.state["successful_env_action_count"] += 1
                self.state["status"] = "completed"
                self.state["final_answer"] = {"text": payload.get("text")}
                observation = {
                    "ok": True,
                    "action_type": "submit_final_answer",
                    "message": "final answer submitted",
                    "data": {"text": payload.get("text")},
                }
                return {"observation": observation, "state": dict(self.state)}

            def finalize_run(
                self,
                *,
                model_turn_count: int | None = None,
                invalid_model_output_count: int | None = None,
                invalid_visible_action_count: int | None = None,
                status: str | None = None,
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                if model_turn_count is not None:
                    self.state["model_turn_count"] = model_turn_count
                if invalid_model_output_count is not None:
                    self.state["invalid_model_output_count"] = invalid_model_output_count
                if invalid_visible_action_count is not None:
                    self.state["invalid_visible_action_count"] = invalid_visible_action_count
                if max_successful_env_actions is not None:
                    self.state["max_successful_env_actions"] = max_successful_env_actions
                if status and self.state["status"] != "completed":
                    self.state["status"] = status
                return dict(self.state)

            def replay(self) -> dict[str, object]:
                return {"run_dir": str(self.run_dir), "state": dict(self.state), "trajectory": [], "summary": {}}

        client = Mock(spec=OpenAICompatibleClient)
        raw_reply = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "reasoning": "The observations are sufficient.",
                                "decision": "finish",
                                "final_answer_text": "final from react",
                            }
                        )
                    }
                }
            ]
        }
        client.last_model_response_record = None

        def _chat(*args: object, **kwargs: object) -> str:
            client.last_model_response_record = {"mode": "chat", "raw_response": raw_reply}
            return str(raw_reply["choices"][0]["message"]["content"])

        client.chat.side_effect = _chat

        with tempfile.TemporaryDirectory() as tmpdir:
            qa_json = Path(tmpdir) / "qa.json"
            qa_json.write_text("{}", encoding="utf-8")
            run_dir = Path(tmpdir) / "run"
            with (
                patch("scimmr.inference.core.runner.QAOperationEnvironment", _FakeEnv),
                patch("scimmr.inference.core.runner.default_page_text_compressor", return_value=None),
                patch("scimmr.inference.core.runner.load_trajectory", return_value=[]),
            ):
                result = run_agentic_answer(
                    client,
                    qa_json=qa_json,
                    run_dir=run_dir,
                    max_agent_turns=50,
                    search_result_count=10,
                    fetch_max_chars=8000,
                    agent_mode="react-json",
                )
            trajectory_rows = [
                json.loads(line)
                for line in (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        self.assertEqual(_FakeEnv.instances[0].actions[0], {"action_type": "submit_final_answer", "text": "final from react"})
        self.assertEqual(result["agent_mode"], "react-json")
        self.assertEqual(result["final_answer"]["text"], "final from react")
        self.assertEqual(result["observations"][0]["decision"], "finish")
        self.assertEqual(result["observations"][0]["reasoning"], "The observations are sufficient.")
        self.assertEqual(client.chat.call_args.kwargs["max_tokens"], 8192)
        interaction_rows = [row for row in trajectory_rows if row.get("event_type") == "interaction_turn"]
        self.assertEqual(len(interaction_rows), 1)
        self.assertEqual(interaction_rows[0]["primary_model_response"]["raw_response"], raw_reply)

    def test_crop_only_react_json_finish_submits_final_answer(self) -> None:
        class _FakeEnv:
            TRAJECTORY_FILE = "trajectory.jsonl"
            instances: list["_FakeEnv"] = []

            def __init__(self, run_dir: Path, **_: object) -> None:
                self.run_dir = Path(run_dir)
                self.task = _Task(reference_nodes={}, question="Q")
                self.actions: list[dict[str, object]] = []
                self.state = {
                    "status": "in_progress",
                    "turn_index": 0,
                    "model_turn_count": 0,
                    "env_action_count": 0,
                    "successful_env_action_count": 0,
                    "failed_env_action_count": 0,
                    "invalid_model_output_count": 0,
                    "invalid_visible_action_count": 0,
                    "max_successful_env_actions": None,
                    "final_answer": None,
                }
                self.instances.append(self)

            def initialize_run(
                self,
                qa_json: Path,
                *,
                question_prefix: str = "",
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                self.state["max_successful_env_actions"] = max_successful_env_actions
                return {"run_dir": str(self.run_dir), "task": {}, "state": dict(self.state)}

            def _read_task(self) -> _Task:
                return self.task

            def _read_state(self) -> SimpleNamespace:
                return SimpleNamespace(**self.state)

            def run_action(self, payload: dict[str, object]) -> dict[str, object]:
                self.actions.append(dict(payload))
                self.state["env_action_count"] += 1
                self.state["turn_index"] = self.state["env_action_count"]
                self.state["successful_env_action_count"] += 1
                self.state["status"] = "completed"
                self.state["final_answer"] = {"text": payload.get("text")}
                observation = {
                    "ok": True,
                    "action_type": "submit_final_answer",
                    "message": "final answer submitted",
                    "data": {"text": payload.get("text")},
                }
                return {"observation": observation, "state": dict(self.state)}

            def finalize_run(
                self,
                *,
                model_turn_count: int | None = None,
                invalid_model_output_count: int | None = None,
                invalid_visible_action_count: int | None = None,
                status: str | None = None,
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                if model_turn_count is not None:
                    self.state["model_turn_count"] = model_turn_count
                if invalid_model_output_count is not None:
                    self.state["invalid_model_output_count"] = invalid_model_output_count
                if invalid_visible_action_count is not None:
                    self.state["invalid_visible_action_count"] = invalid_visible_action_count
                if max_successful_env_actions is not None:
                    self.state["max_successful_env_actions"] = max_successful_env_actions
                if status and self.state["status"] != "completed":
                    self.state["status"] = status
                return dict(self.state)

            def replay(self) -> dict[str, object]:
                return {"run_dir": str(self.run_dir), "state": dict(self.state), "trajectory": [], "summary": {}}

        client = Mock(spec=OpenAICompatibleClient)
        client.chat.return_value = json.dumps(
            {
                "reasoning": "The observations are sufficient.",
                "decision": "finish",
                "final_answer_text": "crop-only final",
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            qa_json = Path(tmpdir) / "qa.json"
            qa_json.write_text("{}", encoding="utf-8")
            run_dir = Path(tmpdir) / "run"
            with (
                patch("scimmr.inference.core.runner.QAOperationEnvironment", _FakeEnv),
                patch("scimmr.inference.core.runner.default_page_text_compressor", return_value=None),
                patch("scimmr.inference.core.runner.load_trajectory", return_value=[]),
            ):
                result = run_agentic_answer(
                    client,
                    qa_json=qa_json,
                    run_dir=run_dir,
                    max_agent_turns=3,
                    search_result_count=10,
                    fetch_max_chars=8000,
                    agent_mode="react-json",
                    agent_image_mode="inline",
                    agent_tool_profile="crop-only",
                )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["invalid_visible_action_count"], 0)
        self.assertEqual(result["final_answer"]["text"], "crop-only final")
        self.assertEqual(
            _FakeEnv.instances[0].actions,
            [{"action_type": "submit_final_answer", "text": "crop-only final"}],
        )

    def test_run_agentic_answer_passes_list_only_search_prompt_to_react_json_agent(self) -> None:
        class _FakeEnv:
            TRAJECTORY_FILE = "trajectory.jsonl"

            def __init__(self, run_dir: Path, **_: object) -> None:
                self.run_dir = Path(run_dir)
                self.task = _Task(reference_nodes={}, question="Q")
                self.state = {
                    "status": "in_progress",
                    "turn_index": 0,
                    "model_turn_count": 0,
                    "env_action_count": 0,
                    "successful_env_action_count": 0,
                    "failed_env_action_count": 0,
                    "invalid_model_output_count": 0,
                    "invalid_visible_action_count": 0,
                    "max_successful_env_actions": None,
                    "final_answer": None,
                }

            def initialize_run(
                self,
                qa_json: Path,
                *,
                question_prefix: str = "",
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                self.state["max_successful_env_actions"] = max_successful_env_actions
                return {"run_dir": str(self.run_dir), "task": {}, "state": dict(self.state)}

            def _read_task(self) -> _Task:
                return self.task

            def _read_state(self) -> SimpleNamespace:
                return SimpleNamespace(**self.state)

            def run_action(self, payload: dict[str, object]) -> dict[str, object]:
                self.state["env_action_count"] += 1
                self.state["turn_index"] = self.state["env_action_count"]
                self.state["successful_env_action_count"] += 1
                self.state["status"] = "completed"
                self.state["final_answer"] = {"text": payload.get("text")}
                observation = {
                    "ok": True,
                    "action_type": "submit_final_answer",
                    "message": "final answer submitted",
                    "data": {"text": payload.get("text")},
                }
                return {"observation": observation, "state": dict(self.state)}

            def finalize_run(
                self,
                *,
                model_turn_count: int | None = None,
                invalid_model_output_count: int | None = None,
                invalid_visible_action_count: int | None = None,
                status: str | None = None,
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                if model_turn_count is not None:
                    self.state["model_turn_count"] = model_turn_count
                if invalid_model_output_count is not None:
                    self.state["invalid_model_output_count"] = invalid_model_output_count
                if invalid_visible_action_count is not None:
                    self.state["invalid_visible_action_count"] = invalid_visible_action_count
                if max_successful_env_actions is not None:
                    self.state["max_successful_env_actions"] = max_successful_env_actions
                if status and self.state["status"] != "completed":
                    self.state["status"] = status
                return dict(self.state)

            def replay(self) -> dict[str, object]:
                return {"run_dir": str(self.run_dir), "state": dict(self.state), "trajectory": [], "summary": {}}

        client = Mock(spec=OpenAICompatibleClient)
        client.chat.return_value = json.dumps(
            {
                "reasoning": "The observations are sufficient.",
                "decision": "finish",
                "final_answer_text": "final from react",
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            qa_json = Path(tmpdir) / "qa.json"
            qa_json.write_text("{}", encoding="utf-8")
            run_dir = Path(tmpdir) / "run"
            with (
                patch("scimmr.inference.core.runner.QAOperationEnvironment", _FakeEnv),
                patch("scimmr.inference.core.runner.default_page_text_compressor", return_value=None),
                patch("scimmr.inference.core.runner.load_trajectory", return_value=[]),
            ):
                run_agentic_answer(
                    client,
                    qa_json=qa_json,
                    run_dir=run_dir,
                    max_agent_turns=50,
                    search_result_count=10,
                    fetch_max_chars=8000,
                    agent_mode="react-json",
                )

        system_prompt = client.chat.call_args.args[0][0]["content"]
        self.assertIn("Search returns only a list of result titles, URLs, and snippets.", system_prompt)
        self.assertIn("Fetch_page reads a specific URL from search results or another relevant resource page.", system_prompt)
        self.assertNotIn("fetch_max_chars", system_prompt)
        self.assertEqual(client.chat.call_args.kwargs["max_tokens"], 8192)

    def test_run_agentic_answer_passes_dynamic_tools_to_tool_only_agent(self) -> None:
        class _FakeEnv:
            TRAJECTORY_FILE = "trajectory.jsonl"

            def __init__(self, run_dir: Path, **_: object) -> None:
                self.run_dir = Path(run_dir)
                self.task = _Task(reference_nodes={}, question="Q")
                self.state = {
                    "status": "in_progress",
                    "turn_index": 0,
                    "model_turn_count": 0,
                    "env_action_count": 0,
                    "successful_env_action_count": 0,
                    "failed_env_action_count": 0,
                    "invalid_model_output_count": 0,
                    "invalid_visible_action_count": 0,
                    "max_successful_env_actions": None,
                    "final_answer": None,
                }

            def initialize_run(
                self,
                qa_json: Path,
                *,
                question_prefix: str = "",
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                self.state["max_successful_env_actions"] = max_successful_env_actions
                return {"run_dir": str(self.run_dir), "task": {}, "state": dict(self.state)}

            def _read_task(self) -> _Task:
                return self.task

            def _read_state(self) -> SimpleNamespace:
                return SimpleNamespace(**self.state)

            def run_action(self, payload: dict[str, object]) -> dict[str, object]:
                self.state["env_action_count"] += 1
                self.state["turn_index"] = self.state["env_action_count"]
                self.state["successful_env_action_count"] += 1
                self.state["status"] = "completed"
                self.state["final_answer"] = {"text": payload.get("text")}
                observation = {
                    "ok": True,
                    "action_type": "submit_final_answer",
                    "message": "final answer submitted",
                    "data": {"text": payload.get("text")},
                }
                return {"observation": observation, "state": dict(self.state)}

            def finalize_run(
                self,
                *,
                model_turn_count: int | None = None,
                invalid_model_output_count: int | None = None,
                invalid_visible_action_count: int | None = None,
                status: str | None = None,
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                if model_turn_count is not None:
                    self.state["model_turn_count"] = model_turn_count
                if invalid_model_output_count is not None:
                    self.state["invalid_model_output_count"] = invalid_model_output_count
                if invalid_visible_action_count is not None:
                    self.state["invalid_visible_action_count"] = invalid_visible_action_count
                if max_successful_env_actions is not None:
                    self.state["max_successful_env_actions"] = max_successful_env_actions
                if status and self.state["status"] != "completed":
                    self.state["status"] = status
                return dict(self.state)

            def replay(self) -> dict[str, object]:
                return {"run_dir": str(self.run_dir), "state": dict(self.state), "trajectory": [], "summary": {}}

        client = Mock(spec=OpenAICompatibleClient)
        client.chat_action.return_value = {"action_type": "finish", "text": "done"}

        with tempfile.TemporaryDirectory() as tmpdir:
            qa_json = Path(tmpdir) / "qa.json"
            qa_json.write_text("{}", encoding="utf-8")
            run_dir = Path(tmpdir) / "run"
            with (
                patch("scimmr.inference.core.runner.QAOperationEnvironment", _FakeEnv),
                patch("scimmr.inference.core.runner.default_page_text_compressor", return_value=None),
                patch("scimmr.inference.core.runner.load_trajectory", return_value=[]),
            ):
                run_agentic_answer(
                    client,
                    qa_json=qa_json,
                    run_dir=run_dir,
                    max_agent_turns=50,
                    search_result_count=10,
                    fetch_max_chars=8000,
                    agent_mode="tool-only",
                )

        tools = client.chat_action.call_args.kwargs["tools"]
        search_tool = next(item for item in tools if item["function"]["name"] == "search")
        fetch_tool = next(item for item in tools if item["function"]["name"] == "fetch_page")
        self.assertIn("return result titles, URLs, and snippets when external paper, method, benchmark", search_tool["function"]["description"])
        self.assertIn("reasoning", search_tool["function"]["parameters"]["properties"])
        self.assertIn("reasoning", fetch_tool["function"]["parameters"]["properties"])
        self.assertNotIn("purpose", fetch_tool["function"]["parameters"]["properties"])
        self.assertEqual(client.chat_action.call_args.kwargs["max_tokens"], 8192)

    def test_fetch_image_attaches_pixels_for_one_turn_only(self) -> None:
        class _FakeEnv:
            TRAJECTORY_FILE = "trajectory.jsonl"
            instances: list["_FakeEnv"] = []

            def __init__(self, run_dir: Path, **_: object) -> None:
                self.run_dir = Path(run_dir)
                self.actions: list[dict[str, object]] = []
                self.state = {
                    "status": "in_progress",
                    "turn_index": 0,
                    "model_turn_count": 0,
                    "env_action_count": 0,
                    "successful_env_action_count": 0,
                    "failed_env_action_count": 0,
                    "invalid_model_output_count": 0,
                    "invalid_visible_action_count": 0,
                    "max_successful_env_actions": None,
                    "final_answer": None,
                }
                self.instances.append(self)

            def initialize_run(self, qa_json: Path, *, question_prefix: str = "", max_successful_env_actions: int | None = None) -> dict[str, object]:
                self.state["max_successful_env_actions"] = max_successful_env_actions
                return {"run_dir": str(self.run_dir), "task": {}, "state": dict(self.state)}

            def _read_task(self) -> _Task:
                return self.task

            def _read_state(self) -> SimpleNamespace:
                return SimpleNamespace(**self.state)

            def run_action(self, payload: dict[str, object]) -> dict[str, object]:
                self.actions.append(dict(payload))
                self.state["env_action_count"] += 1
                self.state["turn_index"] = self.state["env_action_count"]
                self.state["successful_env_action_count"] += 1
                if payload.get("action_type") == "submit_final_answer":
                    self.state["status"] = "completed"
                    self.state["final_answer"] = {"text": payload.get("text")}
                    observation = {"ok": True, "action_type": "submit_final_answer", "message": "final answer submitted", "data": {"text": payload.get("text")}}
                else:
                    observation = {"ok": True, "action_type": str(payload.get("action_type") or ""), "message": "ok", "data": {}}
                return {"observation": observation, "state": dict(self.state)}

            def finalize_run(self, *, model_turn_count: int | None = None, invalid_model_output_count: int | None = None, invalid_visible_action_count: int | None = None, status: str | None = None, max_successful_env_actions: int | None = None) -> dict[str, object]:
                if model_turn_count is not None:
                    self.state["model_turn_count"] = model_turn_count
                if invalid_model_output_count is not None:
                    self.state["invalid_model_output_count"] = invalid_model_output_count
                if invalid_visible_action_count is not None:
                    self.state["invalid_visible_action_count"] = invalid_visible_action_count
                if max_successful_env_actions is not None:
                    self.state["max_successful_env_actions"] = max_successful_env_actions
                if status and self.state["status"] != "completed":
                    self.state["status"] = status
                return dict(self.state)

            def replay(self) -> dict[str, object]:
                return {"run_dir": str(self.run_dir), "state": dict(self.state), "trajectory": [], "summary": {}}

        def image_count(messages: list[dict[str, object]]) -> int:
            content = messages[1]["content"]
            return sum(1 for part in content if isinstance(part, dict) and part.get("type") == "image_url")

        client = Mock(spec=OpenAICompatibleClient)
        image_counts: list[int] = []

        def _chat_action(messages: list[dict[str, object]], **kwargs: object) -> dict[str, object]:
            image_counts.append(image_count(messages))
            if len(image_counts) == 1:
                return {"action_type": "fetch_image", "reasoning": "Need to inspect figure1.", "image_name": "figure1"}
            if len(image_counts) == 2:
                return {"action_type": "search", "reasoning": "Carry-forward: figure1 contains a visible trend that needs context.", "query": "external context"}
            return {"action_type": "finish", "reasoning": "Carry-forward: enough evidence is available.", "text": "done"}

        client.chat_action.side_effect = _chat_action

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            figure_path = root / "figure.png"
            from PIL import Image

            Image.new("RGB", (16, 16), "white").save(figure_path)
            _FakeEnv.task = _Task(
                reference_nodes={
                    "image_1": {"type": "figure_ref", "media_path": str(figure_path), "caption_text": "Figure 1"}
                },
                selected_reference_ids=["image_1"],
                question="Q",
            )
            _FakeEnv.task.base_dir = str(root)
            qa_json = root / "qa.json"
            qa_json.write_text("{}", encoding="utf-8")
            run_dir = root / "run"
            with (
                patch("scimmr.inference.core.runner.QAOperationEnvironment", _FakeEnv),
                patch("scimmr.inference.core.runner.default_page_text_compressor", return_value=None),
                patch("scimmr.inference.core.runner.load_trajectory", return_value=[]),
            ):
                result = run_agentic_answer(
                    client,
                    qa_json=qa_json,
                    run_dir=run_dir,
                    max_agent_turns=5,
                    search_result_count=10,
                    fetch_max_chars=8000,
                    agent_mode="tool-only",
                )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(image_counts, [0, 1, 0])
        self.assertEqual(_FakeEnv.instances[0].actions[0]["action_type"], "search")
        self.assertEqual(_FakeEnv.instances[0].actions[1]["action_type"], "submit_final_answer")

    def test_crop_image_adds_public_crop_name_and_attaches_once(self) -> None:
        class _FakeEnv:
            TRAJECTORY_FILE = "trajectory.jsonl"
            instances: list["_FakeEnv"] = []

            def __init__(self, run_dir: Path, **_: object) -> None:
                self.run_dir = Path(run_dir)
                self.actions: list[dict[str, object]] = []
                self.state = {
                    "status": "in_progress",
                    "turn_index": 0,
                    "model_turn_count": 0,
                    "env_action_count": 0,
                    "successful_env_action_count": 0,
                    "failed_env_action_count": 0,
                    "invalid_model_output_count": 0,
                    "invalid_visible_action_count": 0,
                    "max_successful_env_actions": None,
                    "final_answer": None,
                }
                self.instances.append(self)

            def initialize_run(self, qa_json: Path, *, question_prefix: str = "", max_successful_env_actions: int | None = None) -> dict[str, object]:
                self.state["max_successful_env_actions"] = max_successful_env_actions
                return {"run_dir": str(self.run_dir), "task": {}, "state": dict(self.state)}

            def _read_task(self) -> _Task:
                return self.task

            def _read_state(self) -> SimpleNamespace:
                return SimpleNamespace(**self.state)

            def run_action(self, payload: dict[str, object]) -> dict[str, object]:
                self.actions.append(dict(payload))
                self.state["env_action_count"] += 1
                self.state["turn_index"] = self.state["env_action_count"]
                self.state["successful_env_action_count"] += 1
                if payload.get("action_type") == "crop_image":
                    crop_path = self.run_dir / "crop.png"
                    crop_path.parent.mkdir(parents=True, exist_ok=True)
                    from PIL import Image

                    Image.new("RGB", (8, 8), "white").save(crop_path)
                    observation = {
                        "ok": True,
                        "action_type": "crop_image",
                        "message": "image cropped successfully",
                        "data": {
                            "cropped_image_path": str(crop_path),
                            "pixel_bbox": [0, 0, 8, 8],
                            "image_size": [16, 16],
                        },
                    }
                elif payload.get("action_type") == "submit_final_answer":
                    self.state["status"] = "completed"
                    self.state["final_answer"] = {"text": payload.get("text")}
                    observation = {"ok": True, "action_type": "submit_final_answer", "message": "final answer submitted", "data": {"text": payload.get("text")}}
                else:
                    observation = {"ok": True, "action_type": str(payload.get("action_type") or ""), "message": "ok", "data": {}}
                return {"observation": observation, "state": dict(self.state)}

            def finalize_run(self, *, model_turn_count: int | None = None, invalid_model_output_count: int | None = None, invalid_visible_action_count: int | None = None, status: str | None = None, max_successful_env_actions: int | None = None) -> dict[str, object]:
                if model_turn_count is not None:
                    self.state["model_turn_count"] = model_turn_count
                if invalid_model_output_count is not None:
                    self.state["invalid_model_output_count"] = invalid_model_output_count
                if invalid_visible_action_count is not None:
                    self.state["invalid_visible_action_count"] = invalid_visible_action_count
                if max_successful_env_actions is not None:
                    self.state["max_successful_env_actions"] = max_successful_env_actions
                if status and self.state["status"] != "completed":
                    self.state["status"] = status
                return dict(self.state)

            def replay(self) -> dict[str, object]:
                return {"run_dir": str(self.run_dir), "state": dict(self.state), "trajectory": [], "summary": {}}

        def prompt_text(messages: list[dict[str, object]]) -> str:
            return str(messages[1]["content"][0]["text"])

        def image_count(messages: list[dict[str, object]]) -> int:
            return sum(1 for part in messages[1]["content"] if isinstance(part, dict) and part.get("type") == "image_url")

        client = Mock(spec=OpenAICompatibleClient)
        image_counts: list[int] = []
        prompt_texts: list[str] = []

        def _chat_action(messages: list[dict[str, object]], **kwargs: object) -> dict[str, object]:
            image_counts.append(image_count(messages))
            prompt_texts.append(prompt_text(messages))
            if len(image_counts) == 1:
                return {"action_type": "crop_image", "reasoning": "Need a close-up.", "image_name": "figure1", "bbox": [0, 0, 1, 1]}
            if len(image_counts) == 2:
                return {"action_type": "search", "reasoning": "Carry-forward: figure1_crop1 shows the key label.", "query": "context"}
            return {"action_type": "finish", "reasoning": "Carry-forward: enough evidence.", "text": "done"}

        client.chat_action.side_effect = _chat_action

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            figure_path = root / "figure.png"
            from PIL import Image

            Image.new("RGB", (16, 16), "white").save(figure_path)
            _FakeEnv.task = _Task(
                reference_nodes={
                    "image_1": {"type": "figure_ref", "media_path": str(figure_path), "caption_text": "Figure 1"}
                },
                selected_reference_ids=["image_1"],
                question="Q",
            )
            _FakeEnv.task.base_dir = str(root)
            qa_json = root / "qa.json"
            qa_json.write_text("{}", encoding="utf-8")
            run_dir = root / "run"
            with (
                patch("scimmr.inference.core.runner.QAOperationEnvironment", _FakeEnv),
                patch("scimmr.inference.core.runner.default_page_text_compressor", return_value=None),
                patch("scimmr.inference.core.runner.load_trajectory", return_value=[]),
            ):
                result = run_agentic_answer(
                    client,
                    qa_json=qa_json,
                    run_dir=run_dir,
                    max_agent_turns=5,
                    search_result_count=10,
                    fetch_max_chars=8000,
                    agent_mode="tool-only",
                )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(image_counts, [0, 1, 0])
        self.assertIn("figure1_crop1", prompt_texts[1])
        self.assertIn("figure1_crop1", prompt_texts[2])
        self.assertEqual(_FakeEnv.instances[0].actions[0]["action_type"], "crop_image")
        self.assertEqual(_FakeEnv.instances[0].actions[0]["ref_id"], "image_1")

    def test_crop_only_agent_rejects_unavailable_visible_actions(self) -> None:
        class _FakeEnv:
            TRAJECTORY_FILE = "trajectory.jsonl"
            instances: list["_FakeEnv"] = []

            def __init__(self, run_dir: Path, **_: object) -> None:
                self.run_dir = Path(run_dir)
                self.actions: list[dict[str, object]] = []
                self.state = {
                    "status": "in_progress",
                    "turn_index": 0,
                    "model_turn_count": 0,
                    "env_action_count": 0,
                    "successful_env_action_count": 0,
                    "failed_env_action_count": 0,
                    "invalid_model_output_count": 0,
                    "invalid_visible_action_count": 0,
                    "max_successful_env_actions": None,
                    "final_answer": None,
                }
                self.instances.append(self)

            def initialize_run(
                self,
                qa_json: Path,
                *,
                question_prefix: str = "",
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                self.state["max_successful_env_actions"] = max_successful_env_actions
                return {"run_dir": str(self.run_dir), "task": {}, "state": dict(self.state)}

            def _read_task(self) -> _Task:
                return self.task

            def _read_state(self) -> SimpleNamespace:
                return SimpleNamespace(**self.state)

            def run_action(self, payload: dict[str, object]) -> dict[str, object]:
                self.actions.append(dict(payload))
                self.state["env_action_count"] += 1
                self.state["turn_index"] = self.state["env_action_count"]
                self.state["successful_env_action_count"] += 1
                if payload.get("action_type") == "submit_final_answer":
                    self.state["status"] = "completed"
                    self.state["final_answer"] = {"text": payload.get("text")}
                    observation = {
                        "ok": True,
                        "action_type": "submit_final_answer",
                        "message": "final answer submitted",
                        "data": {"text": payload.get("text")},
                    }
                else:
                    observation = {
                        "ok": True,
                        "action_type": str(payload.get("action_type") or ""),
                        "message": "ok",
                        "data": {},
                    }
                return {"observation": observation, "state": dict(self.state)}

            def finalize_run(
                self,
                *,
                model_turn_count: int | None = None,
                invalid_model_output_count: int | None = None,
                invalid_visible_action_count: int | None = None,
                status: str | None = None,
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                if model_turn_count is not None:
                    self.state["model_turn_count"] = model_turn_count
                if invalid_model_output_count is not None:
                    self.state["invalid_model_output_count"] = invalid_model_output_count
                if invalid_visible_action_count is not None:
                    self.state["invalid_visible_action_count"] = invalid_visible_action_count
                if max_successful_env_actions is not None:
                    self.state["max_successful_env_actions"] = max_successful_env_actions
                if status and self.state["status"] != "completed":
                    self.state["status"] = status
                return dict(self.state)

            def replay(self) -> dict[str, object]:
                return {"run_dir": str(self.run_dir), "state": dict(self.state), "trajectory": [], "summary": {}}

        def image_count(messages: list[dict[str, object]]) -> int:
            return sum(1 for part in messages[1]["content"] if isinstance(part, dict) and part.get("type") == "image_url")

        client = Mock(spec=OpenAICompatibleClient)
        image_counts: list[int] = []

        def _chat_action(messages: list[dict[str, object]], **kwargs: object) -> dict[str, object]:
            image_counts.append(image_count(messages))
            if len(image_counts) == 1:
                return {
                    "action_type": "crop_image",
                    "reasoning": "try an unavailable image name",
                    "image_name": "missing_figure",
                    "bbox": [0.0, 0.0, 0.5, 0.5],
                }
            return {"action_type": "finish", "reasoning": "visual evidence is enough", "text": "done"}

        client.chat_action.side_effect = _chat_action

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            figure_path = root / "figure.png"
            from PIL import Image

            Image.new("RGB", (16, 16), "white").save(figure_path)
            _FakeEnv.task = _Task(
                reference_nodes={
                    "image_1": {"type": "figure_ref", "media_path": str(figure_path), "caption_text": "Figure 1"}
                },
                selected_reference_ids=["image_1"],
                question="Q",
            )
            _FakeEnv.task.base_dir = str(root)
            qa_json = root / "qa.json"
            qa_json.write_text("{}", encoding="utf-8")
            run_dir = root / "run"
            with (
                patch("scimmr.inference.core.runner.QAOperationEnvironment", _FakeEnv),
                patch("scimmr.inference.core.runner.default_page_text_compressor", return_value=None),
                patch("scimmr.inference.core.runner.load_trajectory", return_value=[]),
            ):
                result = run_agentic_answer(
                    client,
                    qa_json=qa_json,
                    run_dir=run_dir,
                    max_agent_turns=3,
                    search_result_count=10,
                    fetch_max_chars=8000,
                    agent_mode="tool-only",
                    agent_image_mode="inline",
                    agent_tool_profile="crop-only",
                )

        first_tool_names = [tool["function"]["name"] for tool in client.chat_action.call_args_list[0].kwargs["tools"]]
        self.assertEqual(first_tool_names, ["crop_image", "finish"])
        self.assertEqual(image_counts, [1, 1])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["invalid_visible_action_count"], 1)
        self.assertEqual(_FakeEnv.instances[0].actions, [{"action_type": "submit_final_answer", "text": "done"}])
        self.assertEqual(result["observations"][0]["observation"]["error_code"], "invalid_visible_action")

    def test_crop_only_agent_warns_to_finish_near_turn_limit(self) -> None:
        class _FakeEnv:
            TRAJECTORY_FILE = "trajectory.jsonl"

            def __init__(self, run_dir: Path, **_: object) -> None:
                self.run_dir = Path(run_dir)
                self.state = {
                    "status": "in_progress",
                    "turn_index": 0,
                    "model_turn_count": 0,
                    "env_action_count": 0,
                    "successful_env_action_count": 0,
                    "failed_env_action_count": 0,
                    "invalid_model_output_count": 0,
                    "invalid_visible_action_count": 0,
                    "max_successful_env_actions": None,
                    "final_answer": None,
                }

            def initialize_run(
                self,
                qa_json: Path,
                *,
                question_prefix: str = "",
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                self.state["max_successful_env_actions"] = max_successful_env_actions
                return {"run_dir": str(self.run_dir), "task": {}, "state": dict(self.state)}

            def _read_task(self) -> _Task:
                return self.task

            def _read_state(self) -> SimpleNamespace:
                return SimpleNamespace(**self.state)

            def run_action(self, payload: dict[str, object]) -> dict[str, object]:
                self.state["env_action_count"] += 1
                self.state["turn_index"] = self.state["env_action_count"]
                self.state["successful_env_action_count"] += 1
                self.state["status"] = "completed"
                self.state["final_answer"] = {"text": payload.get("text")}
                observation = {
                    "ok": True,
                    "action_type": "submit_final_answer",
                    "message": "final answer submitted",
                    "data": {"text": payload.get("text")},
                }
                return {"observation": observation, "state": dict(self.state)}

            def finalize_run(
                self,
                *,
                model_turn_count: int | None = None,
                invalid_model_output_count: int | None = None,
                invalid_visible_action_count: int | None = None,
                status: str | None = None,
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                if model_turn_count is not None:
                    self.state["model_turn_count"] = model_turn_count
                if invalid_model_output_count is not None:
                    self.state["invalid_model_output_count"] = invalid_model_output_count
                if invalid_visible_action_count is not None:
                    self.state["invalid_visible_action_count"] = invalid_visible_action_count
                if max_successful_env_actions is not None:
                    self.state["max_successful_env_actions"] = max_successful_env_actions
                if status and self.state["status"] != "completed":
                    self.state["status"] = status
                return dict(self.state)

            def replay(self) -> dict[str, object]:
                return {"run_dir": str(self.run_dir), "state": dict(self.state), "trajectory": [], "summary": {}}

        def user_text(messages: list[dict[str, object]]) -> str:
            content = messages[1]["content"]
            return "\n".join(
                str(part.get("text") or "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )

        client = Mock(spec=OpenAICompatibleClient)
        prompt_texts: list[str] = []

        def _chat_action(messages: list[dict[str, object]], **kwargs: object) -> dict[str, object]:
            prompt_texts.append(user_text(messages))
            if len(prompt_texts) < 3:
                return {
                    "action_type": "crop_image",
                    "reasoning": "try an unavailable image name",
                    "image_name": "missing_figure",
                    "bbox": [0.0, 0.0, 0.5, 0.5],
                }
            return {"action_type": "finish", "reasoning": "submit best answer", "text": "done"}

        client.chat_action.side_effect = _chat_action

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            figure_path = root / "figure.png"
            from PIL import Image

            Image.new("RGB", (16, 16), "white").save(figure_path)
            _FakeEnv.task = _Task(
                reference_nodes={
                    "image_1": {"type": "figure_ref", "media_path": str(figure_path), "caption_text": "Figure 1"}
                },
                selected_reference_ids=["image_1"],
                question="Q",
            )
            _FakeEnv.task.base_dir = str(root)
            qa_json = root / "qa.json"
            qa_json.write_text("{}", encoding="utf-8")
            run_dir = root / "run"
            with (
                patch("scimmr.inference.core.runner.QAOperationEnvironment", _FakeEnv),
                patch("scimmr.inference.core.runner.default_page_text_compressor", return_value=None),
                patch("scimmr.inference.core.runner.load_trajectory", return_value=[]),
            ):
                result = run_agentic_answer(
                    client,
                    qa_json=qa_json,
                    run_dir=run_dir,
                    max_agent_turns=3,
                    search_result_count=10,
                    fetch_max_chars=8000,
                    agent_mode="tool-only",
                    agent_image_mode="inline",
                    agent_tool_profile="crop-only",
                )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(client.chat_action.call_count, 3)
        self.assertNotIn("Turn-limit instruction", prompt_texts[0])
        self.assertIn("Only two model turns remain including this one", prompt_texts[1])
        self.assertIn("Do not call crop_image again unless", prompt_texts[1])
        self.assertIn("This is the last allowed model turn", prompt_texts[2])
        self.assertIn("Call the finish tool with non-empty text", prompt_texts[2])
        self.assertNotIn("search", "\n".join(prompt_texts).lower())
        self.assertNotIn("fetch", "\n".join(prompt_texts).lower())
        self.assertNotIn("external", "\n".join(prompt_texts).lower())

    def test_run_agentic_answer_continues_after_format_errors(self) -> None:
        """连续格式错误不应提前停止，而是继续直到 max_agent_turns。"""
        class _FakeEnv:
            TRAJECTORY_FILE = "trajectory.jsonl"

            def __init__(self, run_dir: Path, **_: object) -> None:
                self.run_dir = Path(run_dir)
                self.task = _Task(reference_nodes={}, question="Q")
                self.state = {
                    "status": "in_progress",
                    "turn_index": 0,
                    "model_turn_count": 0,
                    "env_action_count": 0,
                    "successful_env_action_count": 0,
                    "failed_env_action_count": 0,
                    "invalid_model_output_count": 0,
                    "invalid_visible_action_count": 0,
                    "max_successful_env_actions": None,
                    "final_answer": None,
                }

            def initialize_run(
                self,
                qa_json: Path,
                *,
                question_prefix: str = "",
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                self.state["max_successful_env_actions"] = max_successful_env_actions
                return {"run_dir": str(self.run_dir), "task": {}, "state": dict(self.state)}

            def _read_task(self) -> _Task:
                return self.task

            def _read_state(self) -> SimpleNamespace:
                return SimpleNamespace(**self.state)

            def run_action(self, payload: dict[str, object]) -> dict[str, object]:
                raise AssertionError("invalid model output should not reach the environment")

            def finalize_run(
                self,
                *,
                model_turn_count: int | None = None,
                invalid_model_output_count: int | None = None,
                invalid_visible_action_count: int | None = None,
                status: str | None = None,
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                if model_turn_count is not None:
                    self.state["model_turn_count"] = model_turn_count
                if invalid_model_output_count is not None:
                    self.state["invalid_model_output_count"] = invalid_model_output_count
                if invalid_visible_action_count is not None:
                    self.state["invalid_visible_action_count"] = invalid_visible_action_count
                if max_successful_env_actions is not None:
                    self.state["max_successful_env_actions"] = max_successful_env_actions
                if status and self.state["status"] != "completed":
                    self.state["status"] = status
                return dict(self.state)

            def replay(self) -> dict[str, object]:
                return {"run_dir": str(self.run_dir), "state": dict(self.state), "trajectory": [], "summary": {}}

        client = Mock(spec=OpenAICompatibleClient)
        client.chat.return_value = "not valid json"

        with tempfile.TemporaryDirectory() as tmpdir:
            qa_json = Path(tmpdir) / "qa.json"
            qa_json.write_text("{}", encoding="utf-8")
            run_dir = Path(tmpdir) / "run"
            with (
                patch("scimmr.inference.core.runner.QAOperationEnvironment", _FakeEnv),
                patch("scimmr.inference.core.runner.default_page_text_compressor", return_value=None),
                patch("scimmr.inference.core.runner.load_trajectory", return_value=[]),
            ):
                result = run_agentic_answer(
                    client,
                    qa_json=qa_json,
                    run_dir=run_dir,
                    max_agent_turns=5,
                    search_result_count=10,
                    fetch_max_chars=8000,
                    agent_mode="react-json",
                )

        self.assertEqual(result["status"], "model_turn_limit_reached")
        self.assertEqual(result["model_turn_count"], 5)
        self.assertEqual(result["invalid_model_output_count"], 5)
        self.assertEqual(result["env_action_count"], 0)
        self.assertEqual(client.chat.call_count, 10)

    def test_run_agentic_answer_continues_after_failed_env_actions(self) -> None:
        """连续环境失败不应提前停止，而是继续直到 max_agent_turns。"""
        class _FakeEnv:
            TRAJECTORY_FILE = "trajectory.jsonl"

            def __init__(self, run_dir: Path, **_: object) -> None:
                self.run_dir = Path(run_dir)
                self.task = _Task(reference_nodes={}, question="Q")
                self.state = {
                    "status": "in_progress",
                    "turn_index": 0,
                    "model_turn_count": 0,
                    "env_action_count": 0,
                    "successful_env_action_count": 0,
                    "failed_env_action_count": 0,
                    "invalid_model_output_count": 0,
                    "invalid_visible_action_count": 0,
                    "max_successful_env_actions": None,
                    "final_answer": None,
                }

            def initialize_run(
                self,
                qa_json: Path,
                *,
                question_prefix: str = "",
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                self.state["max_successful_env_actions"] = max_successful_env_actions
                return {"run_dir": str(self.run_dir), "task": {}, "state": dict(self.state)}

            def _read_task(self) -> _Task:
                return self.task

            def _read_state(self) -> SimpleNamespace:
                return SimpleNamespace(**self.state)

            def run_action(self, payload: dict[str, object]) -> dict[str, object]:
                self.state["env_action_count"] += 1
                self.state["turn_index"] = self.state["env_action_count"]
                self.state["failed_env_action_count"] += 1
                observation = {
                    "ok": False,
                    "action_type": str(payload.get("action_type") or ""),
                    "message": "search provider error",
                    "data": {},
                    "error_code": "search_unavailable",
                    "error_message": "mock search backend unavailable",
                }
                return {"observation": observation, "state": dict(self.state)}

            def finalize_run(
                self,
                *,
                model_turn_count: int | None = None,
                invalid_model_output_count: int | None = None,
                invalid_visible_action_count: int | None = None,
                status: str | None = None,
                max_successful_env_actions: int | None = None,
            ) -> dict[str, object]:
                if model_turn_count is not None:
                    self.state["model_turn_count"] = model_turn_count
                if invalid_model_output_count is not None:
                    self.state["invalid_model_output_count"] = invalid_model_output_count
                if invalid_visible_action_count is not None:
                    self.state["invalid_visible_action_count"] = invalid_visible_action_count
                if max_successful_env_actions is not None:
                    self.state["max_successful_env_actions"] = max_successful_env_actions
                if status and self.state["status"] != "completed":
                    self.state["status"] = status
                return dict(self.state)

            def replay(self) -> dict[str, object]:
                return {"run_dir": str(self.run_dir), "state": dict(self.state), "trajectory": [], "summary": {}}

        client = Mock(spec=OpenAICompatibleClient)
        client.chat_action.side_effect = [
            {"action_type": "search", "query": f"q{i}"} for i in range(1, 6)
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            qa_json = Path(tmpdir) / "qa.json"
            qa_json.write_text("{}", encoding="utf-8")
            run_dir = Path(tmpdir) / "run"
            with (
                patch("scimmr.inference.core.runner.QAOperationEnvironment", _FakeEnv),
                patch("scimmr.inference.core.runner.default_page_text_compressor", return_value=None),
                patch("scimmr.inference.core.runner.load_trajectory", return_value=[]),
            ):
                result = run_agentic_answer(
                    client,
                    qa_json=qa_json,
                    run_dir=run_dir,
                    max_agent_turns=5,
                    search_result_count=10,
                    fetch_max_chars=8000,
                    agent_mode="tool-only",
                )

        self.assertEqual(result["status"], "model_turn_limit_reached")
        self.assertEqual(result["model_turn_count"], 5)
        self.assertEqual(result["env_action_count"], 5)
        self.assertEqual(result["failed_env_action_count"], 5)
        self.assertEqual(result["successful_env_action_count"], 0)
        self.assertEqual(client.chat_action.call_count, 5)

    def test_visible_context_and_actions_use_task_labels(self) -> None:
        task = _Task(
            selected_reference_ids=["image_1", "image_2"],
            reference_nodes={
                "image_1": {"type": "figure_ref", "attributes": {"citation": "Figure 4"}},
                "image_2": {"type": "figure_ref", "attributes": {"citation": "Figure 5"}},
            },
        )
        context = _task_context(task)
        inventory = [
            {"image_name": "figure1", "kind": "original", "ref_id": "image_1"},
            {"image_name": "figure2", "kind": "original", "ref_id": "image_2"},
        ]
        action = _visible_action_to_internal(
            {"action_type": "crop_image", "reasoning": "inspect", "image_name": "figure2", "bbox": [0, 0, 1, 1]},
            task,
            image_inventory=inventory,
        )

        self.assertEqual(context["reference_labels"], ["Figure 1", "Figure 2"])
        self.assertEqual(context["references"][0]["reference_type"], "image")
        self.assertEqual(context["references"][0]["reference_number"], 1)
        self.assertEqual(context["references"][1]["reference_type"], "image")
        self.assertEqual(context["references"][1]["reference_number"], 2)
        self.assertEqual(action["ref_id"], "image_2")
        self.assertNotIn("image_name", action)
        self.assertNotIn("reference_type", action)
        self.assertNotIn("reference_number", action)

    def test_user_content_uses_question_only(self) -> None:
        task = _Task(reference_nodes={})

        content = _user_content(task, question_prefix=RESEARCH_LINES_QUESTION_PREFIX)

        text = content[0]["text"]
        self.assertIn("Question text", text)
        self.assertNotIn("introduction", text.lower())

    def test_direct_evidence_hint_text_uses_visible_reference_labels(self) -> None:
        task = _Task(
            reference_nodes={
                "image_1": {"type": "figure_ref", "attributes": {"citation": "Figure 4"}},
                "table_1": {"type": "table_ref", "attributes": {"citation": "Table 2"}},
            },
            selected_reference_ids=["image_1", "table_1"],
        )
        task.evidence_steps = [
            SimpleNamespace(
                step_id=1,
                derived_node_id="graph_evidence_1",
                derived_statement="The treatment curve is higher than the control curve.",
                source_reference_ids=["image_1"],
            ),
            SimpleNamespace(
                step_id=2,
                derived_node_id="graph_evidence_2",
                derived_statement="The table reports a larger value for method B.",
                source_reference_ids=["table_1"],
            ),
        ]

        text = _direct_evidence_hint_text(task)

        self.assertIn("Evidence hints:", text)
        self.assertIn("Evidence 1 (Figure 1): The treatment curve is higher than the control curve.", text)
        self.assertIn("Evidence 2 (Table 1): The table reports a larger value for method B.", text)
        self.assertNotIn("image_1", text)
        self.assertNotIn("table_1", text)
        self.assertNotIn("graph_evidence", text)

    def test_user_content_with_direct_evidence_hint_keeps_reference_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            figure_path = root / "figure.png"
            from PIL import Image

            Image.new("RGB", (16, 16), "white").save(figure_path)
            task = _Task(
                reference_nodes={
                    "image_1": {"type": "figure_ref", "media_path": str(figure_path), "caption_text": "Figure 1"}
                },
                selected_reference_ids=["image_1"],
            )
            task.base_dir = str(root)
            task.evidence_steps = [
                SimpleNamespace(
                    step_id=1,
                    derived_node_id="graph_evidence_1",
                    derived_statement="The visible marker is stronger in the right panel.",
                    source_reference_ids=["image_1"],
                )
            ]

            content = _user_content(task, extra_text=_direct_evidence_hint_text(task))

        self.assertIn("Evidence 1 (Figure 1): The visible marker is stronger in the right panel.", content[0]["text"])
        self.assertEqual(content[1], {"type": "text", "text": "Figure 1:"})
        self.assertEqual(content[2]["type"], "image_url")

    def test_model_observation_hides_internal_ref_ids(self) -> None:
        task = _Task(reference_nodes={})
        row = {
            "action": {"action_type": "crop_image", "reference_type": "image", "reference_number": 1},
            "observation": {
                "ok": True,
                "action_type": "crop_image",
                "message": "image cropped successfully",
                "data": {
                    "ref_id": "image_1",
                    "source_image_path": "/tmp/image_1.png",
                    "cropped_image_path": "/tmp/crop.png",
                },
            },
        }

        visible = _observation_for_model(row, task)

        self.assertNotIn("ref_id", visible["observation"]["data"])
        self.assertNotIn("source_image_path", visible["observation"]["data"])
        self.assertNotIn("cropped_image_path", visible["observation"]["data"])

    def test_tool_only_prompt_emphasizes_knowledge_exploration(self) -> None:
        prompt = _build_agent_system_prompt(agent_mode="tool-only", research_lines_enabled=True)

        self.assertIn("Research-oriented task policy", prompt)
        self.assertIn("Action selection strategy", prompt)
        self.assertIn("Search results are triage only", prompt)
        self.assertIn("fetch at least one relevant source before relying on it", prompt)
        self.assertIn("If no page is fetched, mention that no external evidence was used", prompt)
        self.assertIn("Avoid repeated crops of the same area unless the previous crop was unreadable", prompt)
        self.assertNotIn("If an action failed", prompt)
        self.assertNotIn("First inspect the provided figures/tables", prompt)
        self.assertNotIn("__INTRO_", prompt)

    def test_react_json_prompt_describes_action_or_finish_json(self) -> None:
        prompt = _build_agent_system_prompt(agent_mode="react-json", research_lines_enabled=False)

        self.assertIn("decision", prompt)
        self.assertIn("reasoning", prompt)
        self.assertIn("showing your reasoning process", prompt)
        self.assertIn("final_answer_text", prompt)
        self.assertIn("figure/table observations", prompt)
        self.assertNotIn("__INTRO_", prompt)
        self.assertIn('"decision":"act"', prompt)
        self.assertIn('"action":{"action_type":"search"', prompt)
        self.assertNotIn("brief reasoning", prompt.lower())
        self.assertNotIn("brief_reasoning", prompt)

    def test_react_json_prompt_describes_list_only_search(self) -> None:
        prompt = _build_agent_system_prompt(agent_mode="react-json", research_lines_enabled=True)

        self.assertIn("Search returns only a list of result titles, URLs, and snippets.", prompt)
        self.assertIn("It does not fetch page text.", prompt)
        self.assertIn(
            "Fetch the text of a specific URL from search results or another relevant project/resource page.",
            prompt,
        )
        self.assertNotIn("fetch_max_chars", prompt)
        self.assertNotIn("top_k", prompt)

    def test_tool_only_prompt_describes_explicit_fetch_page_flow(self) -> None:
        prompt = _build_agent_system_prompt(agent_mode="tool-only", research_lines_enabled=True)

        self.assertIn("Search returns only a list of result titles, URLs, and snippets.", prompt)
        self.assertIn("Every tool call must include `reasoning` explaining your thinking.", prompt)
        self.assertNotIn("fetch_max_chars", prompt)
        self.assertNotIn("VESPO policy staleness Qwen3 mathematical reasoning", prompt)

    def test_prompt_describes_crop_bbox_coordinate_order(self) -> None:
        prompt = _build_agent_system_prompt(agent_mode="tool-only", research_lines_enabled=True)

        self.assertIn("Coordinates use the source image's top-left origin", prompt)

    def test_prompt_describes_finish_stopping_rule(self) -> None:
        prompt = _build_agent_system_prompt(agent_mode="tool-only", research_lines_enabled=True)

        self.assertIn("answer-relevant figure/table evidence has been inspected", prompt)
        self.assertIn("important qualification", prompt)
        self.assertIn("remaining uncertainty would only add minor background", prompt)

    def test_prompt_keeps_question_answering_as_primary_goal(self) -> None:
        prompt = _build_agent_system_prompt(agent_mode="tool-only", research_lines_enabled=True)

        self.assertIn("answering the question", prompt)
        self.assertNotIn("research entry point rather than a narrow stop condition", prompt)

    def test_prompt_does_not_require_all_visible_handles(self) -> None:
        prompt = _build_agent_system_prompt(agent_mode="tool-only", research_lines_enabled=True)

        self.assertNotIn("every distinct visible handle", prompt)
        self.assertIn("answer-relevant figure/table evidence has been inspected", prompt)

    def test_prompt_restricts_search_to_key_uncertainty(self) -> None:
        prompt = _build_agent_system_prompt(agent_mode="tool-only", research_lines_enabled=True)

        self.assertIn("could clarify an answer-relevant uncertainty", prompt)
        self.assertIn("Search results are triage only", prompt)
        self.assertIn("fetch at least one relevant source before relying on it", prompt)

    def test_prompt_describes_search_fetch_relationship(self) -> None:
        prompt = _build_agent_system_prompt(agent_mode="tool-only", research_lines_enabled=True)

        self.assertIn("Search results are triage only", prompt)
        self.assertIn("Do not use search snippets as evidence in the final answer", prompt)
        self.assertIn("If no page is fetched, mention that no external evidence was used", prompt)
        self.assertIn("fetch at least one relevant source before relying on it", prompt)

    def test_model_facing_text_does_not_mention_internal_ref_id(self) -> None:
        prompt = _build_agent_system_prompt(agent_mode="tool-only", research_lines_enabled=True)
        react_prompt = _build_agent_system_prompt(agent_mode="react-json", research_lines_enabled=True)
        correction = _build_observation_history_text(
            [
                {
                    "action": {"action_type": "crop_image", "image_name": "missing"},
                    "observation": {
                        "ok": False,
                        "action_type": "crop_image",
                        "message": "invalid visible action",
                        "data": {},
                        "error_code": "invalid_visible_action",
                        "error_message": "unknown visible image: missing",
                    },
                },
                {
                    "action": {"action_type": "crop_image", "reference_type": "image", "reference_number": 99},
                    "observation": {
                        "ok": False,
                        "action_type": "crop_image",
                        "message": "invalid visible action",
                        "data": {},
                        "error_code": "invalid_visible_action",
                        "error_message": "unknown visible reference: image 99",
                    },
                },
            ]
        )
        tools_text = json.dumps(_action_tools(), ensure_ascii=False)

        combined = "\n".join([prompt, react_prompt, correction, tools_text]).lower()
        self.assertNotIn("internal ref_id", combined)
        self.assertNotIn("internal reference id", combined)
        self.assertNotIn("ref_id", combined)
        self.assertNotIn("hidden reference", combined)
        self.assertNotIn("source_image_path", combined)

    def test_action_tools_include_fetch_image_and_common_reasoning_description(self) -> None:
        tools = _action_tools()
        names = [item["function"]["name"] for item in tools]
        self.assertIn("fetch_image", names)
        fetch_tool = next(item for item in tools if item["function"]["name"] == "fetch_image")
        properties = fetch_tool["function"]["parameters"]["properties"]
        self.assertEqual(set(properties.keys()), {"reasoning", "image_name"})
        self.assertIn("Public working-memory note", properties["reasoning"]["description"])
        self.assertIn("image pixels are shown only once", properties["reasoning"]["description"])
        for tool in tools:
            params = tool["function"]["parameters"]
            if "reasoning" in params.get("properties", {}):
                self.assertIn("Public working-memory note", params["properties"]["reasoning"]["description"])

    def test_agent_prompt_describes_ephemeral_image_visibility(self) -> None:
        prompt = _build_agent_system_prompt(agent_mode="tool-only", research_lines_enabled=True)
        react_prompt = _build_agent_system_prompt(agent_mode="react-json", research_lines_enabled=True)
        for text in (prompt, react_prompt):
            self.assertIn("Image visibility:", text)
            self.assertIn("fetch_image shows one listed image in the next model turn only", text)
            self.assertIn("crop_image creates a new listed crop image", text)
            self.assertIn("carry those facts forward in the next action's reasoning", text)
            self.assertNotIn("brief reasoning", text.lower())
            self.assertNotIn("reasoning_brief", text)

    def test_agent_prompt_lists_fetch_image_action_in_both_modes(self) -> None:
        prompt = _build_agent_system_prompt(agent_mode="tool-only", research_lines_enabled=True)
        react_prompt = _build_agent_system_prompt(agent_mode="react-json", research_lines_enabled=True)
        for text in (prompt, react_prompt):
            # fetch_image is listed as an available action, not only as a tool schema
            self.assertIn("fetch_image", text)
            self.assertIn("Use fetch_image to view an image's pixels", text)
            self.assertIn("must come from the Available images list", text)
            self.assertIn('"image_name":"figure1"', text)
        # react-json mode must also show how to emit fetch_image as an act decision
        self.assertIn('"action":{"action_type":"fetch_image"', react_prompt)
        self.assertIn('"action":{"action_type":"crop_image"', react_prompt)

    def test_crop_tool_schema_uses_public_image_name(self) -> None:
        tools = _action_tools()
        crop_tool = next(item for item in tools if item["function"]["name"] == "crop_image")
        properties = crop_tool["function"]["parameters"]["properties"]
        self.assertEqual(set(properties.keys()), {"reasoning", "image_name", "bbox"})
        self.assertNotIn("reference_type", properties)
        self.assertNotIn("reference_number", properties)
        self.assertIn("Public working-memory note", properties["reasoning"]["description"])

    def test_visible_crop_action_maps_public_image_name_to_environment_ref(self) -> None:
        task = _Task(
            selected_reference_ids=["image_1", "image_2"],
            reference_nodes={
                "image_1": {"type": "figure_ref", "caption_text": "Figure 1"},
                "image_2": {"type": "figure_ref", "caption_text": "Figure 2"},
            },
        )
        task.base_dir = "."
        inventory = [
            {"image_name": "figure1", "kind": "original", "ref_id": "image_1"},
            {"image_name": "figure2", "kind": "original", "ref_id": "image_2"},
        ]

        action = _visible_action_to_internal(
            {"action_type": "crop_image", "reasoning": "inspect", "image_name": "figure2", "bbox": [0, 0, 1, 1]},
            task,
            image_inventory=inventory,
        )

        self.assertEqual(action["ref_id"], "image_2")
        self.assertNotIn("image_name", action)

    def test_observation_history_text_adds_exploration_reminder(self) -> None:
        text = _build_observation_history_text([{"action": {"action_type": "search"}, "observation": {"ok": True}}])

        self.assertIn("Exploration reminder", text)
        self.assertIn('"action_type": "search"', text)

    def test_observation_history_text_adds_submit_formatting_correction(self) -> None:
        text = _build_observation_history_text(
            [
                {
                    "action": {"action_type": "submit_final_answer"},
                    "observation": {
                        "ok": False,
                        "action_type": "submit_final_answer",
                        "message": "invalid action payload",
                        "error_code": "invalid_action",
                        "error_message": "text is required",
                        "data": {},
                    },
                }
            ]
        )

        self.assertIn("Formatting corrections", text)
        self.assertIn("call `finish`", text)
        self.assertIn("non-empty `text` string", text)

    def test_observation_history_text_adds_json_formatting_correction(self) -> None:
        text = _build_observation_history_text(
            [
                {
                    "ok": False,
                    "error": "invalid action output: tool=LLMResponseFormatError: tool call crop_image returned invalid JSON arguments; text=JSONDecodeError: Expecting value",
                }
            ]
        )

        self.assertIn("Formatting corrections", text)
        self.assertIn("valid JSON action", text)

    def test_action_tools_hide_removed_agent_fields(self) -> None:
        tools = _action_tools()

        search_tool = next(item for item in tools if item["function"]["name"] == "search")
        fetch_tool = next(item for item in tools if item["function"]["name"] == "fetch_page")
        crop_tool = next(item for item in tools if item["function"]["name"] == "crop_image")
        self.assertNotIn("evidence_gap", search_tool["function"]["parameters"]["properties"])
        self.assertNotIn("motivation", search_tool["function"]["parameters"]["properties"])
        self.assertNotIn("expected_gain", search_tool["function"]["parameters"]["properties"])
        self.assertNotIn("top_k", search_tool["function"]["parameters"]["properties"])
        self.assertNotIn("max_chars", fetch_tool["function"]["parameters"]["properties"])
        self.assertNotIn("label", crop_tool["function"]["parameters"]["properties"])

        stream = StringIO()
        with redirect_stderr(stream):
            ProgressLogger(enabled=True)("running")

        self.assertIn("running", stream.getvalue())

    def test_action_tools_describe_list_only_search(self) -> None:
        tools = _action_tools()

        search_tool = next(item for item in tools if item["function"]["name"] == "search")
        fetch_tool = next(item for item in tools if item["function"]["name"] == "fetch_page")
        self.assertIn("return result titles, URLs, and snippets when external paper, method, benchmark", search_tool["function"]["description"])
        self.assertIn("reasoning", search_tool["function"]["description"])
        self.assertIn("reasoning", fetch_tool["function"]["description"])
        self.assertNotIn("top_k", search_tool["function"]["parameters"]["properties"])
        self.assertNotIn("max_chars", fetch_tool["function"]["parameters"]["properties"])
        self.assertIn("reasoning", search_tool["function"]["parameters"]["properties"])
        self.assertIn("reasoning", fetch_tool["function"]["parameters"]["properties"])
        self.assertNotIn("purpose", fetch_tool["function"]["parameters"]["properties"])
        self.assertEqual(set(fetch_tool["function"]["parameters"]["required"]), {"url", "reasoning"})

    def test_run_batch_writes_token_usage_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            candidates_dir = root / "candidates"
            candidate_dir = candidates_dir / "candidate_01"
            candidate_dir.mkdir(parents=True)
            qa_json = candidate_dir / "multihop_qa_output.json"
            qa_json.write_text(json.dumps({"candidate_id": "candidate_01"}), encoding="utf-8")
            out_dir = root / "out"

            ns = Namespace(
                candidates_dir=str(candidates_dir),
                out_dir=str(out_dir),
                model="fake-model",
                base_url="http://example.test/v1",
                api_key="EMPTY",
                search_result_count=10,
                fetch_max_chars=8000,
                max_agent_turns=4,
                agent_only=False,
                agent_mode="tool-only",
                quiet_progress=True,
            )

            fake_task = _Task(reference_nodes={}, question="Q")
            with (
                patch("scimmr.inference.core.runner.load_task_view", return_value=fake_task),
                patch(
                    "scimmr.inference.core.runner.run_direct_answer",
                    return_value={
                        "answer": "direct answer",
                        "token_usage": {
                            "total": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
                            "call_count": 1,
                            "usage_available_call_count": 1,
                            "usage_missing_call_count": 0,
                            "by_agent": {},
                            "by_model": {},
                            "calls": [],
                        },
                    },
                ),
                patch(
                    "scimmr.inference.core.runner.run_agentic_answer",
                    return_value={
                        "run_dir": str(out_dir / "candidate_01" / "agentic_run"),
                        "status": "completed",
                        "agent_mode": "tool-only",
                        "question_prefix": "",
                        "final_answer": {"text": "agent answer"},
                        "observations": [],
                        "trajectory": [],
                        "token_usage": {
                            "total": {"input_tokens": 8, "output_tokens": 4, "total_tokens": 12},
                            "call_count": 2,
                            "usage_available_call_count": 2,
                            "usage_missing_call_count": 0,
                            "by_agent": {},
                            "by_model": {},
                            "calls": [],
                        },
                    },
                ),
            ):
                run_batch(ns)

            payload = json.loads((out_dir / "candidate_01_answers.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["token_usage"]["overall"]["total"]["total_tokens"], 17)

    def test_run_batch_structured_output_writes_candidate_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            candidates_dir = root / "candidates"
            candidate_dir = candidates_dir / "candidate_01"
            candidate_dir.mkdir(parents=True)
            qa_json = candidate_dir / "multihop_qa_output.json"
            qa_json.write_text(json.dumps({"candidate_id": "candidate_01"}), encoding="utf-8")
            out_dir = root / "out"

            ns = Namespace(
                candidates_dir=str(candidates_dir),
                out_dir=str(out_dir),
                model="fake-model",
                base_url="http://example.test/v1",
                api_key="EMPTY",
                search_result_count=10,
                fetch_max_chars=8000,
                max_agent_turns=4,
                agent_only=False,
                agent_mode="tool-only",
                quiet_progress=True,
                structured_output=True,
            )

            fake_task = _Task(reference_nodes={}, question="Q")
            with (
                patch("scimmr.inference.core.runner.load_task_view", return_value=fake_task),
                patch(
                    "scimmr.inference.core.runner.run_direct_answer",
                    return_value={"answer": "direct answer", "token_usage": empty_token_usage_summary()},
                ),
                patch(
                    "scimmr.inference.core.runner.run_agentic_answer",
                    return_value={
                        "run_dir": str(out_dir / "candidate_01" / "agentic_run"),
                        "status": "completed",
                        "agent_mode": "tool-only",
                        "question_prefix": "",
                        "final_answer": {"text": "agent answer"},
                        "observations": [],
                        "trajectory": [],
                        "token_usage": empty_token_usage_summary(),
                    },
                ),
            ):
                payload = run_batch(ns)

            self.assertTrue((out_dir / "candidate_01" / "run_record.json").is_file())
            self.assertEqual(payload["outputs"][0]["qa_json"], str(qa_json))

    def test_run_batch_records_direct_evidence_hint_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            candidates_dir = root / "candidates"
            candidate_dir = candidates_dir / "candidate_01"
            candidate_dir.mkdir(parents=True)
            qa_json = candidate_dir / "multihop_qa_output.json"
            qa_json.write_text(json.dumps({"candidate_id": "candidate_01"}), encoding="utf-8")
            figure_path = candidate_dir / "figure.png"
            from PIL import Image

            Image.new("RGB", (16, 16), "white").save(figure_path)
            out_dir = root / "out"

            ns = Namespace(
                candidates_dir=str(candidates_dir),
                out_dir=str(out_dir),
                model="fake-model",
                base_url="http://example.test/v1",
                api_key="EMPTY",
                search_result_count=10,
                fetch_max_chars=8000,
                max_agent_turns=4,
                agent_only=False,
                direct_only=True,
                direct_evidence_mode="hint",
                agent_mode="tool-only",
                agent_image_mode="tool",
                enable_caption_tool=False,
                agent_tool_profile="full",
                quiet_progress=True,
                structured_output=True,
            )

            fake_task = _Task(
                reference_nodes={
                    "image_1": {"type": "figure_ref", "media_path": str(figure_path), "caption_text": "Figure 1"}
                },
                selected_reference_ids=["image_1"],
                question="Q",
            )
            fake_task.base_dir = str(candidate_dir)
            fake_task.evidence_steps = [
                SimpleNamespace(
                    step_id=1,
                    derived_node_id="graph_evidence_1",
                    derived_statement="The plotted response increases after treatment.",
                    source_reference_ids=["image_1"],
                )
            ]
            direct_mock = Mock(return_value={"answer": "direct answer", "token_usage": empty_token_usage_summary()})
            with (
                patch("scimmr.inference.core.runner.load_task_view", return_value=fake_task),
                patch("scimmr.inference.core.runner.run_direct_answer", direct_mock),
            ):
                run_batch(ns)

            direct_mock.assert_called_once()
            self.assertEqual(direct_mock.call_args.kwargs["direct_evidence_mode"], "hint")
            record = json.loads((out_dir / "candidate_01" / "run_record.json").read_text(encoding="utf-8"))
            self.assertEqual(record["direct_evidence_mode"], "hint")
            self.assertTrue(record["direct_reference_media_attached"])
            self.assertEqual(record["direct_evidence_hints"][0]["source_reference_labels"], ["Figure 1"])
            self.assertEqual(
                record["direct_evidence_hints"][0]["derived_statement"],
                "The plotted response increases after treatment.",
            )

    def test_run_batch_records_direct_caption_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            candidates_dir = root / "candidates"
            candidate_dir = candidates_dir / "candidate_01"
            candidate_dir.mkdir(parents=True)
            qa_json = candidate_dir / "multihop_qa_output.json"
            qa_json.write_text(json.dumps({"candidate_id": "candidate_01"}), encoding="utf-8")
            out_dir = root / "out"

            ns = Namespace(
                candidates_dir=str(candidates_dir),
                out_dir=str(out_dir),
                model="fake-model",
                base_url="http://example.test/v1",
                api_key="EMPTY",
                search_result_count=10,
                fetch_max_chars=8000,
                max_agent_turns=4,
                agent_only=False,
                direct_only=True,
                direct_evidence_mode="none",
                direct_input_mode="caption",
                agent_mode="tool-only",
                agent_image_mode="tool",
                enable_caption_tool=False,
                agent_tool_profile="full",
                quiet_progress=True,
                structured_output=True,
            )
            fake_task = _Task(
                reference_nodes={
                    "image_1": {
                        "type": "figure_ref",
                        "attributes": {"citation": "Figure 4"},
                        "caption_text": "Figure 4. Full source caption.",
                    }
                },
                selected_reference_ids=["image_1"],
                question="Q",
            )
            direct_mock = Mock(return_value={"answer": "direct answer", "token_usage": empty_token_usage_summary()})
            with (
                patch("scimmr.inference.core.runner.load_task_view", return_value=fake_task),
                patch("scimmr.inference.core.runner.run_direct_answer", direct_mock),
            ):
                run_batch(ns)

            self.assertEqual(direct_mock.call_args.kwargs["direct_input_mode"], "caption")
            record = json.loads((out_dir / "candidate_01" / "run_record.json").read_text(encoding="utf-8"))
            self.assertEqual(record["direct_input_mode"], "caption")
            self.assertFalse(record["direct_reference_media_attached"])
            self.assertEqual(record["direct_caption_count"], 1)
            self.assertEqual(record["direct_caption_references"][0]["ref_id"], "image_1")
            self.assertEqual(
                record["direct_caption_references"][0]["caption_text"],
                "Figure 4. Full source caption.",
            )

    def test_run_batch_writes_direct_reasoning_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            candidates_dir = root / "candidates"
            candidate_dir = candidates_dir / "candidate_01"
            candidate_dir.mkdir(parents=True)
            qa_json = candidate_dir / "multihop_qa_output.json"
            qa_json.write_text(json.dumps({"candidate_id": "candidate_01"}), encoding="utf-8")
            out_dir = root / "out"

            ns = Namespace(
                candidates_dir=str(candidates_dir),
                out_dir=str(out_dir),
                model="fake-model",
                base_url="http://example.test/v1",
                api_key="EMPTY",
                search_result_count=10,
                fetch_max_chars=8000,
                max_agent_turns=4,
                agent_only=False,
                direct_only=True,
                direct_evidence_mode="none",
                agent_mode="tool-only",
                agent_image_mode="tool",
                enable_caption_tool=False,
                agent_tool_profile="full",
                quiet_progress=True,
                structured_output=True,
            )

            fake_task = _Task(reference_nodes={}, question="Q")
            direct_trace = {
                "readable_fields": {"reasoning_content": "visible reasoning content"},
                "reasoning_tokens": 321,
                "has_readable_reasoning": True,
            }
            direct_mock = Mock(
                return_value={
                    "answer": "direct answer",
                    "token_usage": empty_token_usage_summary(),
                    "direct_raw_model_response": {"raw_response": {"id": "chatcmpl-test"}},
                    "direct_reasoning_trace": direct_trace,
                }
            )
            with (
                patch("scimmr.inference.core.runner.load_task_view", return_value=fake_task),
                patch("scimmr.inference.core.runner.run_direct_answer", direct_mock),
            ):
                run_batch(ns)

            record = json.loads((out_dir / "candidate_01" / "run_record.json").read_text(encoding="utf-8"))
            self.assertEqual(record["direct_reasoning_trace"], direct_trace)
            self.assertEqual(record["direct_raw_model_response"], {"raw_response": {"id": "chatcmpl-test"}})

    def test_run_batch_structured_output_keeps_agentic_payload_for_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            candidates_dir = root / "candidates"
            candidate_dir = candidates_dir / "candidate_01"
            candidate_dir.mkdir(parents=True)
            qa_json = candidate_dir / "multihop_qa_output.json"
            qa_json.write_text(json.dumps({"candidate_id": "candidate_01"}), encoding="utf-8")
            out_dir = root / "out"

            ns = Namespace(
                candidates_dir=str(candidates_dir),
                out_dir=str(out_dir),
                model="fake-model",
                base_url="http://example.test/v1",
                api_key="EMPTY",
                search_result_count=10,
                fetch_max_chars=8000,
                max_agent_turns=4,
                agent_only=True,
                direct_only=False,
                agent_mode="tool-only",
                quiet_progress=True,
                structured_output=True,
            )

            fake_task = _Task(reference_nodes={}, question="Q")
            expected_agentic = {
                "run_dir": str(out_dir / "candidate_01" / "agentic_run"),
                "status": "model_turn_limit_reached",
                "agent_mode": "tool-only",
                "question_prefix": "",
                "final_answer": None,
                "observations": [],
                "trajectory": [],
                "token_usage": empty_token_usage_summary(),
            }
            with (
                patch("scimmr.inference.core.runner.load_task_view", return_value=fake_task),
                patch("scimmr.inference.core.runner.run_agentic_answer", return_value=expected_agentic),
            ):
                run_batch(ns)

            payload = json.loads((out_dir / "candidate_01" / "run_record.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["agentic"]["status"], "model_turn_limit_reached")
            self.assertEqual(payload["agentic"]["run_dir"], expected_agentic["run_dir"])

    def test_run_batch_records_agentic_error_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            candidates_dir = root / "candidates"
            candidate_dir = candidates_dir / "candidate_01"
            candidate_dir.mkdir(parents=True)
            qa_json = candidate_dir / "multihop_qa_output.json"
            qa_json.write_text(json.dumps({"candidate_id": "candidate_01"}), encoding="utf-8")
            out_dir = root / "out"

            ns = Namespace(
                candidates_dir=str(candidates_dir),
                out_dir=str(out_dir),
                model="fake-model",
                base_url="http://example.test/v1",
                api_key="EMPTY",
                search_result_count=10,
                fetch_max_chars=8000,
                max_agent_turns=4,
                agent_only=True,
                direct_only=False,
                agent_mode="tool-only",
                quiet_progress=True,
                structured_output=True,
            )

            fake_task = _Task(reference_nodes={}, question="Q")
            with (
                patch("scimmr.inference.core.runner.load_task_view", return_value=fake_task),
                patch("scimmr.inference.core.runner.run_agentic_answer", side_effect=RuntimeError("boom")),
            ):
                payload = run_batch(ns)

            record = json.loads((out_dir / "candidate_01" / "run_record.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["outputs"][0]["candidate_id"], "candidate_01")
            self.assertEqual(record["agentic_error"], "RuntimeError: boom")
            self.assertEqual(
                record["token_usage"]["agentic"]["total"]["total_tokens"],
                0,
            )

    def test_run_batch_supports_root_level_qa_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            candidates_dir = root / "candidates"
            candidates_dir.mkdir()
            qa_json = candidates_dir / "multihop_qa_output.json"
            qa_json.write_text(json.dumps({"candidate_id": "root"}), encoding="utf-8")
            out_dir = root / "out"

            ns = Namespace(
                candidates_dir=str(candidates_dir),
                out_dir=str(out_dir),
                model="fake-model",
                base_url="http://example.test/v1",
                api_key="EMPTY",
                search_result_count=10,
                fetch_max_chars=8000,
                max_agent_turns=4,
                agent_only=True,
                agent_mode="tool-only",
                quiet_progress=True,
            )

            fake_task = _Task(reference_nodes={}, question="Q", candidate_id="root")
            with (
                patch("scimmr.inference.core.runner.load_task_view", return_value=fake_task),
                patch(
                    "scimmr.inference.core.runner.run_agentic_answer",
                    return_value={
                        "run_dir": str(out_dir / "root" / "agentic_run"),
                        "status": "completed",
                        "agent_mode": "tool-only",
                        "question_prefix": "",
                        "final_answer": {"text": "agent answer"},
                        "observations": [],
                        "trajectory": [],
                        "token_usage": empty_token_usage_summary(),
                    },
                ),
            ):
                payload = run_batch(ns)

            self.assertEqual(payload["outputs"][0]["candidate_id"], "root")
            self.assertTrue((out_dir / "root_answers.json").is_file())

    def test_final_answer_expectation_mentions_new_knowledge(self) -> None:
        text = _final_answer_expectation()

        self.assertIn("key figure/table observations first", text)
        self.assertIn("what new knowledge the exploration uncovered", text)


if __name__ == "__main__":
    unittest.main()
