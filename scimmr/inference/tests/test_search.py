from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import httpx

from scimmr.inference.core.search import (
    JinaPageFetchProvider,
    PageFetchProviderError,
    SerperSearchProvider,
    default_page_fetch_provider,
    default_search_provider,
)


class SearchProviderConfigTests(unittest.TestCase):
    def test_default_providers_use_retrieval_proxy(self) -> None:
        with patch.dict(
            os.environ,
            {
                "SERPER_API_KEY": "serper-key",
                "JINA_API_KEY": "jina-key",
                "RETRIEVAL_PROXY": "http://proxy.example.test:3128",
            },
            clear=False,
        ):
            search_provider = default_search_provider()
            fetch_provider = default_page_fetch_provider()

        self.assertIsInstance(search_provider, SerperSearchProvider)
        self.assertEqual(
            search_provider.proxy,
            "http://proxy.example.test:3128",
        )
        self.assertIsInstance(fetch_provider, JinaPageFetchProvider)
        self.assertEqual(
            fetch_provider.proxy,
            "http://proxy.example.test:3128",
        )


class SerperSearchProviderTests(unittest.TestCase):
    def test_search_retries_retryable_http_status(self) -> None:
        provider = SerperSearchProvider(
            "serper-key",
            proxy="http://proxy.example.test:3128",
            max_retries=2,
            retry_backoff_sec=0.0,
        )
        request = httpx.Request("POST", "https://google.serper.dev/search")
        retry_response = httpx.Response(502, request=request)
        success_response = httpx.Response(
            200,
            request=request,
            json={
                "organic": [
                    {
                        "title": "Result",
                        "link": "https://example.com",
                        "snippet": "Snippet",
                    }
                ]
            },
        )
        with patch(
            "scimmr.inference.core.search.httpx.post",
            side_effect=[retry_response, success_response],
        ) as post_mock:
            results = provider.search("query", top_k=1)

        self.assertEqual(post_mock.call_count, 2)
        self.assertEqual(results[0].title, "Result")
        first_call = post_mock.call_args_list[0]
        self.assertEqual(
            first_call.kwargs["proxy"],
            "http://proxy.example.test:3128",
        )
        self.assertFalse(first_call.kwargs["trust_env"])


class JinaPageFetchProviderTests(unittest.TestCase):
    def test_fetch_retries_on_timeout(self) -> None:
        provider = JinaPageFetchProvider(
            "jina-key",
            proxy="socks5h://127.0.0.1:7891",
            timeout=12.0,
            max_retries=2,
            retry_backoff_sec=0.0,
        )
        request = httpx.Request("GET", "https://r.jina.ai/https://example.com/page")
        success_response = httpx.Response(200, request=request, text="ok body")
        with patch(
            "scimmr.inference.core.search.httpx.get",
            side_effect=[httpx.ReadTimeout("timed out"), success_response],
        ) as get_mock:
            page = provider.fetch("https://example.com/page", max_chars=100)

        self.assertEqual(page.text, "ok body")
        self.assertEqual(page.source, "jina")
        self.assertEqual(get_mock.call_count, 2)
        first_call = get_mock.call_args_list[0]
        self.assertEqual(first_call.kwargs["proxy"], "socks5h://127.0.0.1:7891")
        self.assertFalse(first_call.kwargs["trust_env"])
        self.assertEqual(first_call.kwargs["timeout"], 12.0)

    def test_fetch_does_not_retry_non_retryable_http_status(self) -> None:
        provider = JinaPageFetchProvider("jina-key", max_retries=3, retry_backoff_sec=0.0)
        request = httpx.Request("GET", "https://r.jina.ai/https://example.com/page")
        response = httpx.Response(401, request=request)
        error = httpx.HTTPStatusError("unauthorized", request=request, response=response)
        with patch("scimmr.inference.core.search.httpx.get", side_effect=error) as get_mock:
            with self.assertRaises(PageFetchProviderError) as ctx:
                provider.fetch("https://example.com/page", max_chars=100)

        self.assertEqual(get_mock.call_count, 1)
        self.assertEqual(ctx.exception.code, "fetch_failed")
        self.assertIn("unauthorized", ctx.exception.message)


if __name__ == "__main__":
    unittest.main()
