"""Optional webpage-text compression for fetched external pages."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .search import FetchedPage
from .token_usage import extract_response_token_usage, record_token_usage


class PageCompressionProviderError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class CompressedPage:
    text: str
    provider: str
    model: str
    original_char_count: int
    compressed_char_count: int
    target_char_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "applied": True,
            "provider": self.provider,
            "model": self.model,
            "original_char_count": self.original_char_count,
            "compressed_char_count": self.compressed_char_count,
            "target_char_count": self.target_char_count,
        }


@dataclass(frozen=True)
class PageCompressionContext:
    task_question: str = ""
    action_type: str = ""
    fetch_goal: str = ""
    search_query: str = ""
    search_result_title: str = ""
    search_result_snippet: str = ""

    def to_prompt_block(self) -> str:
        lines: list[str] = []
        if self.task_question:
            lines.append(f"Task question: {self.task_question}")
        if self.action_type:
            lines.append(f"Source action: {self.action_type}")
        if self.fetch_goal:
            lines.append(f"Fetch goal: {self.fetch_goal}")
        if self.search_query:
            lines.append(f"Search query: {self.search_query}")
        if self.search_result_title:
            lines.append(f"Search result title: {self.search_result_title}")
        if self.search_result_snippet:
            lines.append(f"Search result snippet: {self.search_result_snippet}")
        return "\n".join(lines).strip()


class PageTextCompressor(Protocol):
    def compress(
        self,
        page: FetchedPage,
        *,
        target_chars: int,
        context: PageCompressionContext | None = None,
    ) -> CompressedPage: ...


class OpenAICompatiblePageTextCompressor:
    _SYSTEM_PROMPT = (
        "You compress fetched webpage text for a downstream research QA model. "
        "Keep only the information that is useful for later reasoning. Preserve named entities, definitions, "
        "methods, datasets, metrics, dates, numbers, comparisons, explicit negatives, uncertainty, and caveats. "
        "Prioritize information that is relevant to the stated retrieval goal and fetch goal, and de-prioritize "
        "page content that does not help answer that goal. "
        "Remove navigation text, repetition, ads, cookie banners, and boilerplate. "
        "Return plain text only."
    )

    def __init__(self, *, base_url: str, api_key: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key.strip()
        self.model = model.strip()

    def compress(
        self,
        page: FetchedPage,
        *,
        target_chars: int,
        context: PageCompressionContext | None = None,
    ) -> CompressedPage:
        if not self.base_url:
            raise PageCompressionProviderError("compression_unavailable", "OPENAI_BASE_URL is not configured")
        if not self.api_key:
            raise PageCompressionProviderError("compression_unavailable", "OPENAI_API_KEY is not configured")
        if not self.model:
            raise PageCompressionProviderError("compression_unavailable", "COMPRESS_MODEL is not configured")

        capped_target = max(400, int(target_chars))
        goal_block = ""
        if context is not None:
            goal_block = context.to_prompt_block()
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self._SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"URL: {page.url}\n"
                        f"Target length: no more than {capped_target} characters.\n\n"
                        + (
                            f"Retrieval goal and context:\n{goal_block}\n\n"
                            if goal_block
                            else ""
                        )
                        + "Produce a compact note with the page topic, key facts, and any numbers, definitions, "
                        "comparisons, or caveats worth preserving. Emphasize the parts that are most useful for the "
                        "retrieval goal and fetch goal above, and if the page does not actually contain the needed "
                        "information, say that briefly.\n\n"
                        f"Page text:\n{page.text}"
                    ),
                },
            ],
            "temperature": 0,
            "max_tokens": min(1200, max(256, capped_target // 3)),
            "stream": False,
        }
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=120.0,
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            raise PageCompressionProviderError("compression_failed", f"compression request failed: {exc}") from exc
        record_token_usage(
            raw_usage=extract_response_token_usage(data),
            agent="page_text_compressor",
            model=self.model,
            mode="compress_page",
            extra={
                "provider": "openai-compatible",
                "url": page.url,
                "target_char_count": target_chars,
            },
        )

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise PageCompressionProviderError(
                "compression_failed",
                "compression response did not contain message content",
            ) from exc
        text = str(content or "").strip()
        if not text:
            raise PageCompressionProviderError("compression_failed", "compression response returned empty content")
        if len(text) > target_chars:
            text = text[:target_chars].rstrip()
        return CompressedPage(
            text=text,
            provider="openai-compatible",
            model=self.model,
            original_char_count=len(page.text),
            compressed_char_count=len(text),
            target_char_count=target_chars,
        )


def default_page_text_compressor() -> PageTextCompressor | None:
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    model = os.environ.get("COMPRESS_MODEL", "").strip()
    if not base_url or not api_key or not model:
        return None
    return OpenAICompatiblePageTextCompressor(base_url=base_url, api_key=api_key, model=model)


__all__ = [
    "CompressedPage",
    "OpenAICompatiblePageTextCompressor",
    "PageCompressionContext",
    "PageCompressionProviderError",
    "PageTextCompressor",
    "default_page_text_compressor",
]
