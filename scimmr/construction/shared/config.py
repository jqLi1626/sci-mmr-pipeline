"""Runtime configuration scoped to the ``scimmr.construction`` package."""

from __future__ import annotations

import os
from urllib.parse import urlparse

from dotenv import load_dotenv

load_dotenv()

TEXT_MODEL = os.getenv("TEXT_MODEL", "gpt-4o")
VISION_MODEL = os.getenv("VISION_MODEL", TEXT_MODEL)
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", None)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

RETRIEVAL_PROXY = os.getenv("RETRIEVAL_PROXY", "").strip()
LLM_TRUST_ENV = os.getenv("LLM_TRUST_ENV", "").strip().lower() in ("1", "true", "yes")
LLM_HTTP_PROXY = os.getenv("LLM_HTTP_PROXY", "").strip()

_llm_auto = os.getenv("LLM_AUTO_PROXY_FOR_REMOTE", "1").strip().lower()
LLM_AUTO_PROXY_FOR_REMOTE = _llm_auto not in ("0", "false", "no", "off")

_llm_stream_transport = os.getenv("LLM_USE_STREAMING", "1").strip().lower()
LLM_USE_STREAMING = _llm_stream_transport not in ("0", "false", "no", "off")

LLM_STREAM_STDOUT = os.getenv("LLM_STREAM_STDOUT", "").strip().lower() in (
    "1",
    "true",
    "yes",
)

_llm_siu = os.getenv("LLM_STREAM_INCLUDE_USAGE", "1").strip().lower()
LLM_STREAM_INCLUDE_USAGE = _llm_siu not in ("0", "false", "no", "off")

_llm_rt = os.getenv("LLM_REQUEST_TIMEOUT", "1800").strip()
LLM_REQUEST_TIMEOUT: float | None
try:
    if not _llm_rt or _llm_rt.lower() in ("none", "unlimited"):
        LLM_REQUEST_TIMEOUT = None
    else:
        _v = float(_llm_rt)
        LLM_REQUEST_TIMEOUT = None if _v <= 0 else _v
except ValueError:
    LLM_REQUEST_TIMEOUT = 1800.0

_llm_er = os.getenv("LLM_INVOKE_EXTRA_RETRIES", "3").strip()
try:
    _v_er = int(_llm_er)
    LLM_INVOKE_EXTRA_RETRIES = _v_er if _v_er >= -1 else 3
except ValueError:
    LLM_INVOKE_EXTRA_RETRIES = 3

_llm_hma = os.getenv("LLM_INVOKE_HARD_MAX_ATTEMPTS", "12").strip()
try:
    _v_hma = int(_llm_hma)
    LLM_INVOKE_HARD_MAX_ATTEMPTS = _v_hma if _v_hma > 0 else 12
except ValueError:
    LLM_INVOKE_HARD_MAX_ATTEMPTS = 12

_llm_eb = os.getenv("LLM_INVOKE_RETRY_BACKOFF_SEC", "5").strip()
try:
    LLM_INVOKE_RETRY_BACKOFF_SEC = float(_llm_eb) if _llm_eb else 5.0
except ValueError:
    LLM_INVOKE_RETRY_BACKOFF_SEC = 5.0

_llm_ebmax = os.getenv("LLM_INVOKE_RETRY_BACKOFF_MAX_SEC", "120").strip()
try:
    LLM_INVOKE_RETRY_BACKOFF_MAX_SEC = float(_llm_ebmax) if _llm_ebmax else 120.0
except ValueError:
    LLM_INVOKE_RETRY_BACKOFF_MAX_SEC = 120.0


def endpoint_url_is_local(url: str | None) -> bool:
    """True when ``url`` points at loopback."""
    u = (url or "").strip()
    if not u:
        return False
    try:
        netloc = urlparse(u).netloc.split("@")[-1]
        host = netloc.split(":")[0].strip("[]").lower()
    except Exception:
        return False
    return host in ("localhost", "127.0.0.1", "::1")


def resolve_llm_openai_proxy(base_url: str | None = None) -> str | None:
    """
    Proxy URL for ChatOpenAI:
    - local base_url: direct
    - remote: prefer LLM_HTTP_PROXY, then RETRIEVAL_PROXY when auto-proxy is enabled
    """
    eff = OPENAI_BASE_URL if base_url is None or not str(base_url).strip() else base_url
    if endpoint_url_is_local(eff):
        return None
    if LLM_TRUST_ENV:
        return None
    if LLM_HTTP_PROXY:
        return LLM_HTTP_PROXY
    if LLM_AUTO_PROXY_FOR_REMOTE and RETRIEVAL_PROXY:
        return RETRIEVAL_PROXY
    return None
