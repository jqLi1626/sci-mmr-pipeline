"""Best-effort JSON object extraction from model text."""

from __future__ import annotations

import json
import re
from typing import Any


def extract_json_object(text: str) -> dict[str, Any]:
    """
    Parse the first top-level JSON object from model output.
    Supports:
    - direct JSON object text
    - fenced ```json ... ``` blocks
    - mixed prose with an embedded first balanced JSON object
    """
    raw = (text or "").strip()
    if not raw:
        raise ValueError("empty model content")

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        return parsed

    fence = re.match(r"^```(?:json)?\s*\n?", raw, re.IGNORECASE)
    if fence:
        fenced = raw[fence.end() :]
        fenced = re.sub(r"\n?```\s*$", "", fenced, flags=re.IGNORECASE).strip()
        try:
            parsed = json.loads(fenced)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            return parsed
        raw = fenced

    depth = 0
    start = -1
    in_string = False
    escape = False
    for idx, ch in enumerate(raw):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            if depth == 0:
                start = idx
            depth += 1
            continue
        if ch != "}":
            continue
        if depth <= 0:
            continue
        depth -= 1
        if depth != 0 or start < 0:
            continue
        blob = raw[start : idx + 1]
        try:
            parsed = json.loads(blob)
        except json.JSONDecodeError:
            start = -1
            continue
        if isinstance(parsed, dict):
            return parsed
        start = -1

    raise ValueError("no JSON object found in model content")
