"""Network-backed search and page-fetch providers for the QA operation agent."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Protocol

import httpx


class SearchProviderError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class PageFetchProviderError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    source: str

    def to_dict(self) -> dict[str, str]:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "source": self.source,
        }


@dataclass(frozen=True)
class FetchedPage:
    url: str
    text: str
    source: str

    def to_dict(self) -> dict[str, str]:
        return {
            "url": self.url,
            "text": self.text,
            "source": self.source,
        }


class SearchProvider(Protocol):
    def search(self, query: str, *, top_k: int) -> list[SearchResult]: ...


class PageFetchProvider(Protocol):
    def fetch(self, url: str, *, max_chars: int) -> FetchedPage: ...


def _normalize_proxy(proxy: str | None) -> str | None:
    value = (proxy or "").strip()
    return value or None


def _request_kwargs(proxy: str | None) -> dict[str, object]:
    if not proxy:
        return {}
    return {"proxy": proxy, "trust_env": False}


def _is_retryable_fetch_error(exc: httpx.HTTPError) -> bool:
    if isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
        ),
    ):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {408, 425, 429, 500, 502, 503, 504}
    return False


class SerperSearchProvider:
    _ENDPOINT = "https://google.serper.dev/search"

    def __init__(
        self,
        api_key: str,
        *,
        proxy: str | None = None,
        timeout: float = 20.0,
        max_retries: int = 3,
        retry_backoff_sec: float = 0.5,
    ):
        self.api_key = api_key.strip()
        self.proxy = _normalize_proxy(proxy)
        self.timeout = max(1.0, float(timeout))
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_sec = max(0.0, float(retry_backoff_sec))

    def search(self, query: str, *, top_k: int) -> list[SearchResult]:
        if not self.api_key:
            raise SearchProviderError("search_unavailable", "SERPER_API_KEY is not configured")
        try:
            for attempt in range(self.max_retries + 1):
                try:
                    response = httpx.post(
                        self._ENDPOINT,
                        headers={
                            "X-API-KEY": self.api_key,
                            "Content-Type": "application/json",
                        },
                        json={"q": query},
                        timeout=self.timeout,
                        **_request_kwargs(self.proxy),
                    )
                    response.raise_for_status()
                    payload = response.json()
                    break
                except httpx.HTTPError as exc:
                    if attempt >= self.max_retries or not _is_retryable_fetch_error(exc):
                        raise
                    if self.retry_backoff_sec > 0:
                        time.sleep(self.retry_backoff_sec * (attempt + 1))
        except httpx.HTTPError as exc:
            raise SearchProviderError("search_failed", f"search request failed: {exc}") from exc
        organic = payload.get("organic")
        if not isinstance(organic, list):
            return []
        results: list[SearchResult] = []
        for item in organic[:top_k]:
            if not isinstance(item, dict):
                continue
            results.append(
                SearchResult(
                    title=str(item.get("title") or ""),
                    url=str(item.get("link") or ""),
                    snippet=str(item.get("snippet") or ""),
                    source="serper",
                )
            )
        return results


class JinaPageFetchProvider:
    _ENDPOINT_PREFIX = "https://r.jina.ai/"

    def __init__(
        self,
        api_key: str,
        *,
        proxy: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        retry_backoff_sec: float = 1.0,
    ):
        self.api_key = api_key.strip()
        self.proxy = _normalize_proxy(proxy)
        self.timeout = max(1.0, float(timeout))
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_sec = max(0.0, float(retry_backoff_sec))

    def fetch(self, url: str, *, max_chars: int) -> FetchedPage:
        if not self.api_key:
            raise PageFetchProviderError("fetch_unavailable", "JINA_API_KEY is not configured")
        if not url.strip():
            raise PageFetchProviderError("invalid_url", "url is required")
        last_exc: httpx.HTTPError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = httpx.get(
                    self._ENDPOINT_PREFIX + url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=self.timeout,
                    **_request_kwargs(self.proxy),
                )
                response.raise_for_status()
                text = response.text
                return FetchedPage(url=url, text=text[:max_chars], source="jina")
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt >= self.max_retries or not _is_retryable_fetch_error(exc):
                    raise PageFetchProviderError("fetch_failed", f"page fetch failed: {exc}") from exc
                if self.retry_backoff_sec > 0:
                    time.sleep(self.retry_backoff_sec * (attempt + 1))
        if last_exc is not None:
            raise PageFetchProviderError("fetch_failed", f"page fetch failed: {last_exc}") from last_exc
        text = response.text
        return FetchedPage(url=url, text=text[:max_chars], source="jina")


def default_search_provider() -> SearchProvider:
    return SerperSearchProvider(
        os.environ.get("SERPER_API_KEY", ""),
        proxy=os.environ.get("RETRIEVAL_PROXY", ""),
        max_retries=3,
        retry_backoff_sec=0.5,
    )


def default_page_fetch_provider() -> PageFetchProvider:
    return JinaPageFetchProvider(
        os.environ.get("JINA_API_KEY", ""),
        proxy=os.environ.get("RETRIEVAL_PROXY", ""),
    )


__all__ = [
    "FetchedPage",
    "JinaPageFetchProvider",
    "PageFetchProvider",
    "PageFetchProviderError",
    "SearchProvider",
    "SearchProviderError",
    "SearchResult",
    "SerperSearchProvider",
    "default_page_fetch_provider",
    "default_search_provider",
]
