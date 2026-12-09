"""二次遍历：用 LLM 检验论证边是否「上下文中可删冗余」，不默认改图。"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from scimmr.construction.schemas.minimality import MINIMALITY_AUDIT_JSON_SCHEMA
from scimmr.construction.subgraph_closure import ARGUMENT_EDGE_TYPES
from scimmr.construction.shared.config import TEXT_MODEL
from scimmr.construction.shared.json_parse import extract_json_object
from scimmr.construction.shared.llm import build_llm, invoke_llm, invoke_structured_llm

logger = logging.getLogger(__name__)

MINIMALITY_AUDIT_SYSTEM = """你是科学论证结构审稿人。输入包含论文正文片段（可能截断）与一份 argument graph 的节点与边。

图中节点类型仅为：claim, evidence, figure_ref, table_ref, established_basis。
边类型仅为：supported_by（claim 指向支撑它的 evidence/claim/established_basis）、proven_by（evidence 指向图/表）。

你的任务：对**列出的每一条边**判断在正文语境下该支撑是否为**必要**，还是**上下文中可删冗余**（去掉后论证仍充分、或明显重复）。

`extractor_rationale`表示构图模型对该边写的一句理由，**仅供参考**；裁决仍以正文为准。

保守原则：若正文信息不足或不确定，一律判 **necessary**；不要编造文中没有的依据。

输出**单个** JSON 对象（不要 markdown），**必须以字符 `{` 开头**；禁止输出顶层 JSON 数组（不要用 `[` 开头）。
``verdict`` 只能是 ``necessary`` 或 ``redundant_in_context``；不要输出 ``support`` / ``unsupported`` 或其它取值。

严格使用下列结构：
{
  "edge_reviews": [
    {
      "source": "<与输入一致的 source 节点 id>",
      "target": "<与输入一致的 target 节点 id>",
      "edge_type": "supported_by | proven_by",
      "verdict": "necessary | redundant_in_context",
      "one_line_reason": "<一句中文>"
    }
  ],
}

必须：``edge_reviews`` 的长度与输入 ``edges_to_review`` 数组长度一致，顺序一致，逐条对应。

示例：
好例子 1（necessary）：
{
  "source": "evidence_a",
  "target": "claim_main",
  "edge_type": "supported_by",
  "verdict": "necessary",
  "one_line_reason": "正文明确把该观察作为推出主结论的直接依据，删除后论证会缺关键前提。"
}

好例子 2（redundant_in_context）：
{
  "source": "evidence_b",
  "target": "claim_main",
  "edge_type": "supported_by",
  "verdict": "redundant_in_context",
  "one_line_reason": "这条边与另一条已保留边表达的是同一观察对同一结论的重复支撑，删去后论证仍完整。"
}

坏例子：
- 输出 `unsupported`、`maybe`、`partly_needed` 等 schema 外 verdict。
- 改写 `source` / `target` / `edge_type`，不与输入待审边逐条对齐。
- 因为正文不够清楚就轻率判成 `redundant_in_context`；信息不足时应判 `necessary`。"""


def _truncate(s: str, max_chars: int) -> str:
    t = (s or "").strip()
    if len(t) <= max_chars:
        return t
    return t[: max_chars - 3] + "..."


def _strip_json_fence(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return raw
    fence = re.match(r"^```(?:json)?\s*\n?", raw, re.IGNORECASE)
    if fence:
        raw = raw[fence.end() :]
        raw = re.sub(r"\n?```\s*$", "", raw, flags=re.IGNORECASE).strip()
    return raw


def _parse_first_json_value(text: str) -> Any | None:
    """从任意前缀文本中切出第一个平衡的 JSON 对象或数组并 ``json.loads``。"""
    start = -1
    for i, c in enumerate(text):
        if c in "[{":
            start = i
            break
    if start < 0:
        return None
    stack: list[str] = []
    in_string = False
    escape = False
    for j in range(start, len(text)):
        ch = text[j]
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
            stack.append("{")
        elif ch == "[":
            stack.append("[")
        elif ch == "}":
            if not stack or stack[-1] != "{":
                return None
            stack.pop()
            if not stack:
                blob = text[start : j + 1]
                try:
                    return json.loads(blob)
                except json.JSONDecodeError:
                    return None
        elif ch == "]":
            if not stack or stack[-1] != "[":
                return None
            stack.pop()
            if not stack:
                blob = text[start : j + 1]
                try:
                    return json.loads(blob)
                except json.JSONDecodeError:
                    return None
    return None


def _normalize_minimality_verdict(raw: str) -> str:
    """将常见别名映射到 necessary / redundant_in_context（未知则保守为 necessary）。"""
    v = (raw or "").strip().lower().replace(" ", "_").replace("-", "_")
    redundant_aliases = {
        "redundant_in_context",
        "redundant",
        "repeat",
        "duplicate",
        "optional",
        "skippable",
        "superfluous",
    }
    if v in redundant_aliases:
        return "redundant_in_context"
    necessary_aliases = {
        "necessary",
        "needed",
        "required",
        "support",
        "supported",
        "valid",
        "yes",
        "keep",
    }
    if v in necessary_aliases:
        return "necessary"
    # 误判任务时的 unsupported：不自动标冗余，避免误删边
    if v in {"unsupported", "invalid", "no", "reject", "contradicted"}:
        return "necessary"
    return "necessary"


def _coerce_edge_review_row(
    item: dict[str, Any],
    edges_to_review: list[dict[str, Any]],
    idx: int,
) -> dict[str, str] | None:
    fb = edges_to_review[idx] if idx < len(edges_to_review) else {}
    s = str(item.get("source") or fb.get("source", "")).strip()
    t = str(item.get("target") or fb.get("target", "")).strip()
    et = str(item.get("edge_type") or item.get("type") or "").strip().lower()
    if et not in ARGUMENT_EDGE_TYPES:
        et = str(fb.get("edge_type", "")).strip().lower()
    if not s or not t or et not in ARGUMENT_EDGE_TYPES:
        return None
    reason = item.get("one_line_reason") or item.get("reason") or item.get("rationale") or ""
    verdict = _normalize_minimality_verdict(str(item.get("verdict", "")))
    return {
        "source": s,
        "target": t,
        "edge_type": et,
        "verdict": verdict,
        "one_line_reason": str(reason).strip() or "(无)",
    }


def parse_minimality_audit_response(
    raw: str,
    edges_to_review: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """
    解析模型输出为 ``{"edge_reviews": [...]}``。
    兼容：顶层数组、``reason`` 字段、``support``/``unsupported`` verdict、前后缀说明文字。
    """
    text = _strip_json_fence(str(raw))
    if not text:
        return None

    data: Any = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = _parse_first_json_value(text)
    if data is None:
        try:
            data = extract_json_object(text)
        except (ValueError, json.JSONDecodeError):
            return None

    recovered: str | None = None
    if isinstance(data, list):
        slice_list = data[: len(edges_to_review)]
        reviews: list[dict[str, str]] = []
        for i, it in enumerate(slice_list):
            if not isinstance(it, dict):
                continue
            row = _coerce_edge_review_row(it, edges_to_review, i)
            if row is not None:
                reviews.append(row)
        out: dict[str, Any] = {
            "edge_reviews": reviews,
            "_parse_recovered": "top_level_array",
        }
        return out

    if not isinstance(data, dict):
        return None

    reviews_raw = data.get("edge_reviews")
    if not isinstance(reviews_raw, list):
        alt = data.get("reviews")
        if isinstance(alt, list):
            reviews_raw = alt
            recovered = "reviews_key_alias"

    if not isinstance(reviews_raw, list):
        return None

    reviews = []
    for i, it in enumerate(reviews_raw[: len(edges_to_review)]):
        if not isinstance(it, dict):
            continue
        row = _coerce_edge_review_row(it, edges_to_review, i)
        if row is not None:
            reviews.append(row)
    out = {k: v for k, v in data.items() if k != "edge_reviews"}
    out["edge_reviews"] = reviews
    if recovered:
        out["_parse_recovered"] = recovered
    return out


def build_graph_audit_payload(
    doc: dict[str, Any],
    *,
    max_label_len: int = 200,
) -> dict[str, Any]:
    """供 LLM 阅读的紧凑图描述 + 待审边列表。"""
    nodes = doc.get("nodes") or []
    edges = doc.get("edges") or []
    node_by_id: dict[str, dict[str, Any]] = {}
    slim_nodes: list[dict[str, str]] = []
    for n in nodes:
        if not isinstance(n, dict) or not n.get("id"):
            continue
        nid = str(n["id"])
        node_by_id[nid] = n
        lab = str(n.get("label", "") or "")
        if len(lab) > max_label_len:
            lab = lab[: max_label_len - 1] + "…"
        slim_nodes.append(
            {
                "id": nid,
                "type": str(n.get("type", "") or ""),
                "label": lab,
            }
        )

    to_review: list[dict[str, str]] = []
    for e in edges:
        if not isinstance(e, dict):
            continue
        et = str(e.get("type", "") or "").strip().lower()
        if et not in ARGUMENT_EDGE_TYPES:
            continue
        s, t = str(e.get("source", "")), str(e.get("target", ""))
        if not s or not t:
            continue
        sl = str(node_by_id.get(s, {}).get("label", "") or s)
        tl = str(node_by_id.get(t, {}).get("label", "") or t)
        if len(sl) > max_label_len:
            sl = sl[: max_label_len - 1] + "…"
        if len(tl) > max_label_len:
            tl = tl[: max_label_len - 1] + "…"
        entry: dict[str, str] = {
            "source": s,
            "target": t,
            "edge_type": et,
            "source_label_hint": sl,
            "target_label_hint": tl,
        }
        rat = e.get("rationale")
        if rat is None and isinstance(e.get("attributes"), dict):
            rat = e["attributes"].get("rationale")
        if rat is not None and str(rat).strip():
            entry["extractor_rationale"] = _truncate(str(rat).strip(), max_label_len)
        to_review.append(entry)

    return {
        "article_id": doc.get("article_id"),
        "article_summary": str(doc.get("article_summary", "") or "").strip(),
        "nodes": slim_nodes,
        "edges_to_review": to_review,
    }


def summarize_minimality_audit(audit: dict[str, Any]) -> dict[str, Any]:
    reviews = audit.get("edge_reviews")
    if not isinstance(reviews, list):
        reviews = []
    redundant_sb = redundant_pb = 0
    necessary_sb = necessary_pb = 0
    for r in reviews:
        if not isinstance(r, dict):
            continue
        v = str(r.get("verdict", "") or "").strip().lower()
        et = str(r.get("edge_type", "") or "").strip().lower()
        is_red = v in {"redundant_in_context", "redundant"}
        if et == "supported_by":
            if is_red:
                redundant_sb += 1
            else:
                necessary_sb += 1
        elif et == "proven_by":
            if is_red:
                redundant_pb += 1
            else:
                necessary_pb += 1
    return {
        "edge_review_count": len(reviews),
        "redundant_supported_by": redundant_sb,
        "redundant_proven_by": redundant_pb,
        "necessary_supported_by": necessary_sb,
        "necessary_proven_by": necessary_pb,
        "summary": str(audit.get("summary", "") or "").strip(),
    }


def run_minimality_audit_llm(
    doc: dict[str, Any],
    body_text: str,
    *,
    model: str | None = None,
    temperature: float = 0.1,
    max_body_chars: int = 24_000,
) -> dict[str, Any]:
    """
    调用 LLM 返回 ``edge_reviews`` + ``summary``。
    若解析失败则返回带 ``error`` 字段的字典。
    """
    payload = build_graph_audit_payload(doc)
    edges_n = len(payload.get("edges_to_review") or [])
    if edges_n == 0:
        return {
            "edge_reviews": [],
            "summary": "图中无待审的 supported_by / proven_by 边。",
            "error": "no_edges",
        }

    body_block = _truncate(body_text, max_body_chars)
    user = (
        "下列 JSON 中 `edges_to_review` 为待审边列表（顺序固定）。请按系统说明输出逐条 verdict。\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + "\n\n--- 论文正文片段（可能截断） ---\n"
        + body_block
    )
    llm = build_llm(model or TEXT_MODEL, temperature)
    messages = [
        SystemMessage(content=MINIMALITY_AUDIT_SYSTEM),
        HumanMessage(content=user),
    ]
    edges_to_review = payload.get("edges_to_review") or []
    try:
        structured = invoke_structured_llm(
            llm,
            MINIMALITY_AUDIT_JSON_SCHEMA,
            messages,
            agent="scimmr.construction.minimality_audit_structured",
            method="json_schema",
            strict=True,
        )
        parsed = structured.get("parsed")
        if isinstance(parsed, dict):
            data = parsed
        else:
            logger.warning("minimality audit structured output returned no parsed dict; falling back")
            reply = invoke_llm(llm, messages, agent="scimmr.construction.minimality_audit")
            if isinstance(reply, AIMessage):
                raw = reply.content
                if isinstance(raw, list):
                    raw = "".join(
                        str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in raw
                    )
            else:
                raw = str(getattr(reply, "content", ""))
            data = parse_minimality_audit_response(str(raw), edges_to_review)
    except Exception as e:
        logger.warning("minimality audit structured output failed; falling back to text JSON parse: %s", e)
        reply = invoke_llm(llm, messages, agent="scimmr.construction.minimality_audit")
        if isinstance(reply, AIMessage):
            raw = reply.content
            if isinstance(raw, list):
                raw = "".join(
                    str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in raw
                )
        else:
            raw = str(getattr(reply, "content", ""))
        data = parse_minimality_audit_response(str(raw), edges_to_review)
    if data is None:
        logger.warning("minimality audit JSON parse failed")
        return {"error": "parse_failed", "raw_preview": str(raw)[:800]}

    reviews = data.get("edge_reviews")
    if not isinstance(reviews, list):
        return {"error": "missing_edge_reviews", "raw_preview": str(raw)[:800]}

    if len(reviews) == 0 and edges_n > 0:
        logger.warning("minimality audit: no valid edge_reviews after coerce")
        return {"error": "coerce_empty", "raw_preview": str(raw)[:800]}

    if len(reviews) != edges_n:
        logger.warning(
            "minimality audit length mismatch: expected %d reviews, got %d",
            edges_n,
            len(reviews),
        )
        data["_warning"] = f"expected_{edges_n}_got_{len(reviews)}"
    return data


def prune_redundant_edges(
    doc: dict[str, Any],
    audit: dict[str, Any],
) -> dict[str, Any]:
    """
    根据 audit 中 ``verdict`` 为 redundant_in_context / redundant 的边从 ``edges`` 中删除。
    返回新文档（浅拷贝顶层，nodes 共享引用）。
    """
    reviews = audit.get("edge_reviews")
    if not isinstance(reviews, list):
        return doc

    drop: set[tuple[str, str, str]] = set()
    for r in reviews:
        if not isinstance(r, dict):
            continue
        v = str(r.get("verdict", "") or "").strip().lower()
        if v not in {"redundant_in_context", "redundant"}:
            continue
        s, t = str(r.get("source", "")), str(r.get("target", ""))
        et = str(r.get("edge_type", "") or "").strip().lower()
        if s and t and et:
            drop.add((s, t, et))

    if not drop:
        return doc

    edges = doc.get("edges") or []
    new_edges = []
    for e in edges:
        if not isinstance(e, dict):
            continue
        s, t = str(e.get("source", "")), str(e.get("target", ""))
        et = str(e.get("type", "") or "").strip().lower()
        if (s, t, et) in drop:
            continue
        new_edges.append(e)

    out = dict(doc)
    out["edges"] = new_edges
    meta = dict(doc.get("meta") or {})
    meta["minimality_pruned"] = True
    meta["minimality_pruned_edge_count"] = len(edges) - len(new_edges)
    out["meta"] = meta
    return out
