from __future__ import annotations

import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from scimmr.construction.shared.llm import (
    collect_llm_token_usage,
    invoke_llm,
    invoke_structured_llm,
    summarize_llm_token_usage,
)


class FakeLLM:
    model_name = "fake-model"

    def invoke(self, messages):
        _ = messages
        return AIMessage(
            content="ok",
            usage_metadata={
                "input_tokens": 12,
                "output_tokens": 5,
                "total_tokens": 17,
            },
        )


class AlwaysFailLLM:
    model_name = "always-fail-model"

    def __init__(self) -> None:
        self.invoke_call_count = 0
        self.structured_invoke_call_count = 0

    def invoke(self, messages):
        _ = messages
        self.invoke_call_count += 1
        raise RuntimeError("retryable invoke failure")

    def with_structured_output(self, schema, *, method, include_raw, strict):
        _ = (schema, method, include_raw, strict)
        parent = self

        class _Runnable:
            def invoke(self, messages):
                _ = messages
                parent.structured_invoke_call_count += 1
                raise RuntimeError("retryable structured failure")

        return _Runnable()


class LLMUsageTests(unittest.TestCase):
    def test_invoke_llm_records_provider_reported_token_usage(self) -> None:
        with (
            patch("scimmr.construction.shared.llm.LLM_USE_STREAMING", False),
            collect_llm_token_usage() as calls,
        ):
            invoke_llm(FakeLLM(), [], agent="test.agent")

        summary = summarize_llm_token_usage(calls)

        self.assertEqual(summary["call_count"], 1)
        self.assertEqual(summary["usage_available_call_count"], 1)
        self.assertEqual(summary["usage_missing_call_count"], 0)
        self.assertEqual(summary["total"]["input_tokens"], 12)
        self.assertEqual(summary["total"]["output_tokens"], 5)
        self.assertEqual(summary["total"]["total_tokens"], 17)
        self.assertEqual(summary["by_agent"]["test.agent"]["total_tokens"], 17)
        self.assertEqual(summary["by_model"]["fake-model"]["total_tokens"], 17)
        self.assertEqual(summary["calls"][0]["agent"], "test.agent")

    def test_invoke_llm_infinite_retry_mode_still_respects_hard_attempt_cap(self) -> None:
        llm = AlwaysFailLLM()

        with (
            patch("scimmr.construction.shared.llm.LLM_USE_STREAMING", False),
            patch("scimmr.construction.shared.llm.LLM_INVOKE_EXTRA_RETRIES", -1),
            patch("scimmr.construction.shared.llm.LLM_INVOKE_HARD_MAX_ATTEMPTS", 3),
            patch("scimmr.construction.shared.llm._is_retryable_openai_transport_error", return_value=True),
            patch("scimmr.construction.shared.llm.time.sleep"),
        ):
            with self.assertRaisesRegex(RuntimeError, "retryable invoke failure"):
                invoke_llm(llm, [], agent="test.agent")

        self.assertEqual(llm.invoke_call_count, 3)

    def test_invoke_structured_llm_infinite_retry_mode_still_respects_hard_attempt_cap(self) -> None:
        llm = AlwaysFailLLM()

        with (
            patch("scimmr.construction.shared.llm.LLM_INVOKE_EXTRA_RETRIES", -1),
            patch("scimmr.construction.shared.llm.LLM_INVOKE_HARD_MAX_ATTEMPTS", 2),
            patch("scimmr.construction.shared.llm._is_retryable_openai_transport_error", return_value=True),
            patch("scimmr.construction.shared.llm.time.sleep"),
        ):
            with self.assertRaisesRegex(RuntimeError, "retryable structured failure"):
                invoke_structured_llm(
                    llm,
                    {"type": "object"},
                    [],
                    agent="test.structured",
                )

        self.assertEqual(llm.structured_invoke_call_count, 2)


if __name__ == "__main__":
    unittest.main()
