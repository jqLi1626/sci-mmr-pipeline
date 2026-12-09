"""Probe whether the configured OpenAI-compatible gateway can actually serve a model."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scimmr.construction.shared.config import OPENAI_BASE_URL, OPENAI_API_KEY, VISION_MODEL
from scimmr.construction.shared.llm import build_llm, invoke_llm, invoke_structured_llm, message_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=VISION_MODEL, help="Model name to probe.")
    parser.add_argument(
        "--base-url",
        default=OPENAI_BASE_URL,
        help="OpenAI-compatible base URL. Defaults to OPENAI_BASE_URL from .env.",
    )
    parser.add_argument(
        "--api-key",
        default=OPENAI_API_KEY,
        help="API key. Defaults to OPENAI_API_KEY from .env.",
    )
    parser.add_argument(
        "--skip-model-list",
        action="store_true",
        help="Skip GET /models before probing chat completions.",
    )
    return parser.parse_args()


def _auth_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def fetch_models(base_url: str, api_key: str) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/models"
    response = requests.get(url, headers=_auth_headers(api_key), timeout=30)
    return {
        "status_code": response.status_code,
        "body": response.json() if response.content else None,
    }


def probe_text(model: str) -> dict[str, Any]:
    llm = build_llm(model, 0.0)
    reply = invoke_llm(
        llm,
        [HumanMessage(content="Reply with exactly OK.")],
        agent="tools.check_model_availability.text",
    )
    return {"ok": True, "text": message_text(reply)}


def probe_structured(model: str) -> dict[str, Any]:
    llm = build_llm(model, 0.0)
    schema = {
        "name": "availability_probe",
        "schema": {
            "type": "object",
            "properties": {
                "status": {"type": "string"},
                "model_echo": {"type": "string"},
            },
            "required": ["status", "model_echo"],
            "additionalProperties": False,
        },
    }
    result = invoke_structured_llm(
        llm,
        schema,
        [HumanMessage(content=f"Return status=ok and model_echo={model}.")],
        agent="tools.check_model_availability.structured",
        method="json_schema",
        strict=True,
    )
    return {"ok": True, "parsed": result.get("parsed"), "raw_text": result.get("raw_text")}


def main() -> int:
    load_dotenv()
    args = parse_args()

    if not args.base_url:
        print(json.dumps({"ok": False, "stage": "config", "error": "missing base_url"}, ensure_ascii=False, indent=2))
        return 2
    if not args.api_key:
        print(json.dumps({"ok": False, "stage": "config", "error": "missing api_key"}, ensure_ascii=False, indent=2))
        return 2

    summary: dict[str, Any] = {
        "base_url": args.base_url,
        "model": args.model,
        "env_model": os.getenv("VISION_MODEL"),
    }

    if not args.skip_model_list:
        try:
            model_info = fetch_models(args.base_url, args.api_key)
            summary["models"] = model_info
        except Exception as exc:
            summary["models"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        summary["text_probe"] = probe_text(args.model)
    except Exception as exc:
        summary["text_probe"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        summary["structured_probe"] = probe_structured(args.model)
    except Exception as exc:
        summary["structured_probe"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    text_ok = bool(summary.get("text_probe", {}).get("ok"))
    structured_ok = bool(summary.get("structured_probe", {}).get("ok"))
    return 0 if text_ok and structured_ok else 1


if __name__ == "__main__":
    sys.exit(main())
