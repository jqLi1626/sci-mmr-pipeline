"""Render multihop QA gold trajectories into an offline rubric-review HTML."""

from __future__ import annotations

import html
import json
import base64
import mimetypes
import re
from pathlib import Path
from typing import Any

from scimmr.construction.core.viz.graph_html import build_vis_payload, ensure_local_vis_asset
from scimmr.construction.core.viz.qa_common import (
    edges_for_vis,
    node_lookup,
    node_text,
    script_json,
)
from scimmr.construction.core.qa.reference_aliases import build_question_reference_aliases
from scimmr.construction.shared.reference_nodes import reference_citation_label, reference_display_text, resolve_reference_media_paths


def _read_qa_input(qa_input: dict[str, Any] | Path | str) -> tuple[dict[str, Any], Path | None]:
    if isinstance(qa_input, (str, Path)):
        path = Path(qa_input).expanduser().resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        return data, path
    return qa_input, None


def _edge_lookup(edges: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    out: dict[tuple[str, str], dict[str, str]] = {}
    for edge in edges:
        source = str(edge.get("source") or "").strip()
        target = str(edge.get("target") or "").strip()
        if source and target:
            out[(source, target)] = edge
    return out


def _truncate_text(text: str, limit: int = 180) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


_LEADING_REFERENCE_LABEL_RE = re.compile(
    r"(?im)^(?P<indent>\s*)(?:fig(?:ure)?\.?|table)\s+\d+[A-Za-z]?\s*[\.:：、)]\s*"
)


def _strip_leading_reference_labels(text: str) -> str:
    return _LEADING_REFERENCE_LABEL_RE.sub(lambda match: match.group("indent"), str(text or "")).strip()


def _reference_ids_for_aliases(data: dict[str, Any]) -> list[str]:
    llm_question = data.get("llm_question")
    if isinstance(llm_question, dict):
        ids = llm_question.get("involved_reference_ids")
        if isinstance(ids, list) and ids:
            return [str(item).strip() for item in ids if str(item).strip()]
    ids = data.get("selected_reference_ids")
    if isinstance(ids, list) and ids:
        return [str(item).strip() for item in ids if str(item).strip()]
    return []


def _reference_alias_by_id(data: dict[str, Any], subgraph: dict[str, Any]) -> dict[str, str]:
    ref_ids = _reference_ids_for_aliases(data)
    nodes = subgraph.get("nodes") if isinstance(subgraph, dict) else []
    if not ref_ids or not isinstance(nodes, list):
        return {}
    return {
        str(alias.get("reference_id") or "").strip(): str(alias.get("question_alias_label") or "").strip()
        for alias in build_question_reference_aliases({"nodes": nodes}, ref_ids)
        if isinstance(alias, dict)
    }


def _reference_media_item(
    node: dict[str, Any],
    *,
    qa_dir: Path | None,
    alias_by_reference_id: dict[str, str],
) -> dict[str, Any] | None:
    media_paths = resolve_reference_media_paths(node, base_dir=qa_dir)
    if not media_paths:
        return None
    media_path = next((path for path in media_paths if path.is_file()), media_paths[0])
    reference_id = str(node.get("id") or "").strip()
    display_label = str(
        alias_by_reference_id.get(reference_id)
        or reference_citation_label(node)
        or reference_display_text(node)
        or reference_id
    ).strip()
    return {
        "reference_id": reference_id,
        "reference_type": str(node.get("type") or "").strip(),
        "label": display_label,
        "caption_text": _strip_leading_reference_labels(str(node.get("caption_text") or node.get("label") or "")),
        "image_url": _data_url_for_file(media_path) if media_path.is_file() else str(media_path),
    }


def _data_url_for_file(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _dialogue_by_step(payload: dict[str, Any]) -> dict[int, dict[str, Any]]:
    planner = payload.get("llm_question_planner")
    if not isinstance(planner, dict):
        return {}
    evidence_dialogues = planner.get("evidence_dialogues")
    if not isinstance(evidence_dialogues, list):
        return {}
    out: dict[int, dict[str, Any]] = {}
    for item in evidence_dialogues:
        if not isinstance(item, dict):
            continue
        try:
            step = int(item.get("step"))
        except (TypeError, ValueError):
            continue
        out[step] = item
    return out


def _standard_summary_by_step(payload: dict[str, Any]) -> dict[int, str]:
    standard = payload.get("llm_standard_answer")
    if not isinstance(standard, dict):
        return {}
    steps = standard.get("trajectory_steps")
    if not isinstance(steps, list):
        return {}
    out: dict[int, str] = {}
    for item in steps:
        if not isinstance(item, dict):
            continue
        try:
            step = int(item.get("step"))
        except (TypeError, ValueError):
            continue
        text = str(item.get("summary") or "").strip()
        if text:
            out[step] = text
    return out


def _review_payload(data: dict[str, Any], *, qa_path: Path | None) -> dict[str, Any]:
    subgraph = data.get("subgraph")
    if not isinstance(subgraph, dict):
        raise ValueError("QA 数据缺少可用的 subgraph")
    gold_derivation = data.get("gold_derivation")
    if not isinstance(gold_derivation, dict):
        raise ValueError("QA 数据缺少 gold_derivation")
    execution_plan = gold_derivation.get("preferred_claim_execution_plan")
    if not isinstance(execution_plan, dict):
        raise ValueError("QA 数据缺少 preferred_claim_execution_plan")
    steps = execution_plan.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("QA 数据缺少可评测的 execution plan steps")

    qa_dir = qa_path.parent if qa_path is not None else None
    node_by_id = node_lookup(subgraph)
    edges = edges_for_vis(subgraph)
    edge_by_pair = _edge_lookup(edges)
    standard_summary = _standard_summary_by_step(data)
    dialogue_by_step = _dialogue_by_step(data)
    alias_by_reference_id = _reference_alias_by_id(data, subgraph)

    review_steps: list[dict[str, Any]] = []
    review_edges: list[dict[str, Any]] = []
    referenced_edge_ids: set[str] = set()

    for edge in edges:
        source = str(edge.get("source") or "").strip()
        target = str(edge.get("target") or "").strip()
        edge_id = f"{source}__{target}"
        review_edges.append(
            {
                "id": edge_id,
                "source": source,
                "target": target,
                "label": str(edge.get("label") or "").strip(),
                "rationale": str(edge.get("rationale") or "").strip(),
            }
        )

    for raw_step in steps:
        if not isinstance(raw_step, dict):
            continue
        try:
            step_no = int(raw_step.get("step"))
        except (TypeError, ValueError):
            continue
        derived_node_id = str(raw_step.get("derived_node_id") or "").strip()
        derived_node_type = str(raw_step.get("derived_node_type") or "").strip()
        derived_statement = str(raw_step.get("derived_statement") or "").strip()
        source_node_ids = [str(item).strip() for item in raw_step.get("source_node_ids") or [] if str(item).strip()]
        source_reference_ids = [str(item).strip() for item in raw_step.get("source_reference_ids") or [] if str(item).strip()]
        dependency_step_ids: list[int] = []
        for value in raw_step.get("dependency_step_ids") or []:
            try:
                dependency_step_ids.append(int(value))
            except (TypeError, ValueError):
                continue

        linked_edge_ids: list[str] = []
        for source_id in source_node_ids:
            edge = edge_by_pair.get((derived_node_id, source_id))
            if edge is None:
                continue
            edge_id = f"{derived_node_id}__{source_id}"
            linked_edge_ids.append(edge_id)
            referenced_edge_ids.add(edge_id)

        ref_items: list[dict[str, Any]] = []
        for ref_id in source_reference_ids:
            ref_node = node_by_id.get(ref_id)
            if not isinstance(ref_node, dict):
                continue
            item = _reference_media_item(ref_node, qa_dir=qa_dir, alias_by_reference_id=alias_by_reference_id)
            if item is not None:
                ref_items.append(item)

        dialogue = dialogue_by_step.get(step_no) or {}
        key_region = dialogue.get("key_region")
        key_region_list = key_region if isinstance(key_region, list) and len(key_region) == 4 else []

        display_summary = standard_summary.get(step_no, "") or derived_statement
        review_steps.append(
            {
                "step": step_no,
                "step_kind": str(raw_step.get("step_kind") or "").strip(),
                "derived_node_id": derived_node_id,
                "derived_node_type": derived_node_type,
                "derived_node_label": node_text(derived_node_id, node_by_id),
                "derived_statement": derived_statement,
                "standard_summary": standard_summary.get(step_no, ""),
                "display_summary": _truncate_text(display_summary, 220),
                "source_node_ids": source_node_ids,
                "source_node_labels": [
                    {
                        "node_id": source_id,
                        "node_type": str((node_by_id.get(source_id) or {}).get("type") or "").strip(),
                        "label": node_text(source_id, node_by_id),
                    }
                    for source_id in source_node_ids
                ],
                "source_reference_ids": source_reference_ids,
                "dependency_step_ids": dependency_step_ids,
                "linked_edge_ids": linked_edge_ids,
                "reference_items": ref_items,
                "key_region": key_region_list,
            }
        )

    payload = build_vis_payload(list(subgraph.get("nodes") or []), edges, max_label=28)
    review_nodes: list[dict[str, Any]] = []
    for node in payload.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        node_id = str(node.get("id") or "").strip()
        source = node_by_id.get(node_id) or {}
        review_nodes.append(
            {
                "id": node_id,
                "type": str(source.get("type") or node.get("group") or "").strip(),
                "label": _truncate_text(str(source.get("label") or source.get("caption_text") or node.get("title") or node_id), 180),
                "full_label": str(source.get("label") or source.get("caption_text") or node.get("title") or node_id).strip(),
            }
        )

    final_answer = ""
    llm_standard_answer = data.get("llm_standard_answer")
    if isinstance(llm_standard_answer, dict):
        final_answer = str(llm_standard_answer.get("answer") or "").strip()

    final_claim_id = ""
    final_claim_text = ""
    if review_steps:
        final_step = review_steps[-1]
        final_claim_id = str(final_step.get("derived_node_id") or "").strip()
        final_claim_text = str(final_step.get("derived_statement") or "").strip()

    candidate_id = str(data.get("candidate_id") or "").strip() or "root"
    review_edge_ids = {item["id"] for item in review_edges}
    referenced_edge_ids &= review_edge_ids

    return {
        "meta": {
            "source_path": str(qa_path) if qa_path is not None else "",
            "article_id": str(data.get("article_id") or "").strip(),
            "discipline": str(data.get("discipline") or "").strip(),
            "candidate_id": candidate_id,
            "question": str(((data.get("llm_question") or {}) if isinstance(data.get("llm_question"), dict) else {}).get("question") or "").strip(),
            "final_answer": final_answer,
            "final_claim_id": final_claim_id,
            "final_claim_text": final_claim_text,
        },
        "graph": {
            "vis_payload": payload,
            "review_nodes": review_nodes,
            "review_edges": review_edges,
            "referenced_edge_ids": sorted(referenced_edge_ids),
        },
        "steps": review_steps,
    }


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Gold Trajectory Rubric Review</title>
  <script type="text/javascript" src="__VIS_NETWORK_SRC__"></script>
  <style>
    * { box-sizing: border-box; }
    html, body { margin: 0; height: 100%; }
    body { font-family: "Segoe UI", system-ui, sans-serif; background: #0f1218; color: #e7ebf2; line-height: 1.5; }
    .page { display: grid; grid-template-columns: minmax(320px, 0.58fr) minmax(720px, 1.42fr); gap: 18px; height: 100vh; padding: 18px; }
    .panel { min-height: 0; background: #141a22; border: 1px solid #243041; border-radius: 14px; overflow: hidden; }
    .left-panel { display: grid; grid-template-rows: auto minmax(150px, 0.34fr) auto minmax(320px, 0.66fr); }
    .panel-head { padding: 14px 16px; border-bottom: 1px solid #243041; background: #111720; }
    .panel-head h2 { margin: 0; font-size: 0.98rem; color: #eef2f8; }
    .panel-head .hint { margin-top: 6px; font-size: 12px; color: #7f8ca2; }
    .step-list { min-height: 0; overflow-y: auto; padding: 12px; display: grid; gap: 8px; align-content: start; }
    .step-card { border: 1px solid #29364a; border-radius: 12px; background: #161f2b; padding: 10px 12px; cursor: pointer; transition: border-color 120ms ease, background 120ms ease, transform 120ms ease; }
    .step-card:hover { border-color: #47658b; }
    .step-card.active { border-color: #76adff; background: #182536; box-shadow: 0 8px 24px rgba(0,0,0,0.22); transform: translateY(-1px); }
    .step-card.reviewed { border-color: #4cb782; background: #152b20; }
    .step-card.passed { border-color: #4cb782; }
    .step-card.failed { border-color: #be5f5f; background: #21191d; }
    .step-card-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
    .step-index { color: #8ebcff; font-size: 12px; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; }
    .step-kind { color: #95a2b7; font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; }
    .step-state { display: inline-flex; align-items: center; padding: 3px 8px; border-radius: 999px; background: #202b3a; color: #9db0ca; font-size: 11px; }
    .step-state.reviewed { background: #163d2a; color: #a7f3c2; border: 1px solid #42a66f; }
    .answer-card { border-top: 1px solid #243041; padding: 14px 16px; background: #10161d; }
    .answer-card h3 { margin: 0 0 8px; font-size: 13px; color: #a7b4c8; text-transform: uppercase; letter-spacing: 0.06em; }
    .answer-card .answer-text { color: #dce6f2; white-space: pre-wrap; font-size: 14px; max-height: 180px; overflow-y: auto; }
    .answer-check { margin-top: 12px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .answer-check label { display: inline-flex; align-items: center; gap: 8px; font-size: 13px; color: #dce6f2; }
    .right-panel { display: grid; grid-template-rows: auto minmax(0, 1fr); }
    .graph-wrap { position: relative; min-height: 320px; border-top: 1px solid #243041; background: radial-gradient(circle at top, #151c27 0%, #10151d 62%, #0f141a 100%); }
    #graph-net { width: 100%; height: 100%; min-height: 320px; }
    .question-card { border-top: 1px solid #243041; padding: 12px 14px; background: #111720; }
    .question-card h3 { margin: 0 0 8px; font-size: 12px; color: #99accc; text-transform: uppercase; letter-spacing: 0.06em; }
    .question-card .question-text { color: #edf4ff; font-size: 13px; max-height: 110px; overflow-y: auto; white-space: pre-wrap; }
    .detail-wrap { min-height: 0; overflow-y: auto; padding: 16px; display: grid; gap: 14px; align-content: start; }
    .detail-wrap.evidence-focus {
      grid-template-columns: minmax(280px, 0.46fr) minmax(560px, 1.54fr);
      align-items: start;
      overflow: hidden;
    }
    .step-review-column { display: grid; gap: 14px; }
    .detail-wrap.evidence-focus .step-review-column {
      grid-column: 1;
      grid-row: 1;
      height: 100%;
      min-height: 0;
      overflow: auto;
      padding-right: 4px;
    }
    .detail-wrap.evidence-focus #evidence-media-section {
      grid-column: 2;
      grid-row: 1;
      height: 100%;
      min-height: 0;
      overflow: auto;
    }
    .section { border: 1px solid #263345; border-radius: 12px; background: #131b25; padding: 14px; }
    .section h3 { margin: 0 0 10px; font-size: 13px; color: #99accc; text-transform: uppercase; letter-spacing: 0.06em; }
    .kv { display: grid; gap: 8px; }
    .kv-row { display: grid; gap: 4px; }
    .kv-key { color: #7f91ab; font-size: 12px; }
    .kv-value { color: #eef3fa; font-size: 14px; white-space: pre-wrap; }
    .inline-code { font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; color: #d4e3ff; }
    .status-row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    .status-row label { display: inline-flex; align-items: center; gap: 8px; color: #dce6f2; font-size: 13px; }
    .badge { display: inline-flex; align-items: center; gap: 6px; padding: 4px 8px; border-radius: 999px; background: #1d2735; color: #a1b0c4; font-size: 12px; }
    .dep-list, .node-list { display: grid; gap: 8px; }
    .dep-item, .node-item { border: 1px solid #2a374a; border-radius: 10px; background: #151f2c; padding: 10px 12px; }
    .dep-item.ready { border-color: #4aa678; }
    .dep-item.missing { border-color: #7c5e35; }
    .media-card { border: 1px solid #2a374a; border-radius: 12px; overflow: hidden; background: #0f141b; }
    .media-head { padding: 10px 12px; border-bottom: 1px solid #223042; background: #121923; color: #dbe5f3; font-size: 13px; }
    .media-caption { margin-top: 4px; color: #91a2ba; font-size: 12px; }
    .media-stage { position: relative; background: #0b1017; padding: 12px; }
    .media-stage img { display: block; width: 100%; max-height: min(74vh, 940px); object-fit: contain; border-radius: 10px; background: #fff; }
    .media-stage svg { position: absolute; inset: 12px; width: calc(100% - 24px); height: calc(100% - 24px); pointer-events: none; }
    .bbox-rect { fill: rgba(255, 190, 92, 0.18); stroke: #ffbe5c; stroke-width: 2; vector-effect: non-scaling-stroke; }
    textarea { width: 100%; min-height: 108px; resize: vertical; border: 1px solid #32445d; border-radius: 10px; background: #101720; color: #e9eef6; padding: 10px 12px; font: inherit; }
    .empty { color: #8795aa; font-size: 13px; }
    .review-btn { appearance: none; border: 1px solid #3d4b62; background: #17202d; color: #d9e5f2; padding: 8px 12px; border-radius: 10px; cursor: pointer; font-size: 13px; }
    .review-btn.pass.active { border-color: #48a86f; background: #1e5537; color: #d9ffea; }
    .review-btn.fail.active { border-color: #be5f5f; background: #58252b; color: #ffd9dd; }
    .criterion-row { display: grid; gap: 8px; margin-bottom: 12px; }
    .criterion-label { color: #b8c4d6; font-size: 13px; }
    .criterion-group { margin-top: 12px; display: grid; gap: 12px; }
    @media (max-width: 1180px) {
      .page { grid-template-columns: 1fr; height: auto; }
      .left-panel, .right-panel { min-height: 420px; }
      .detail-wrap.evidence-focus { grid-template-columns: 1fr; overflow-y: auto; }
      .detail-wrap.evidence-focus .step-review-column,
      .detail-wrap.evidence-focus #evidence-media-section,
      .detail-wrap.evidence-focus .current-step-section,
      .detail-wrap.evidence-focus .notes-section {
        grid-column: auto;
        grid-row: auto;
        height: auto;
        max-height: none;
        overflow: visible;
      }
    }
  </style>
</head>
<body>
  <main class="page">
    <section class="panel left-panel">
      <div class="panel-head">
        <h2>执行轨迹</h2>
        <div class="hint">只做步骤导航；选中 step 后在右侧查看完整对比。</div>
      </div>
      <div class="step-list" id="step-list"></div>
      <div class="question-card">
        <h3>题目</h3>
        <div class="question-text" id="question-text"></div>
      </div>
      <div class="graph-wrap">
        <div id="graph-net"></div>
      </div>
    </section>
    <section class="panel right-panel">
      <div class="panel-head">
        <h2>当前 Step 对比</h2>
        <div class="hint">右侧展示选中 step 的完整内容、图像/key_region、依赖和评审按钮。</div>
      </div>
      <div class="detail-wrap">
        <div class="step-review-column">
          <div class="section current-step-section">
            <h3>当前 Step</h3>
            <div class="kv" id="step-detail"></div>
            <div class="criterion-group">
              <div class="criterion-row">
                <div class="criterion-label">轨迹是否与真实轨迹一致</div>
                <div class="status-row">
                  <button type="button" class="review-btn pass" id="trajectory-match-pass">一致</button>
                  <button type="button" class="review-btn fail" id="trajectory-match-fail">不一致</button>
                </div>
              </div>
              <div class="criterion-row">
                <div class="criterion-label">轨迹描述是否自然</div>
                <div class="status-row">
                  <button type="button" class="review-btn pass" id="natural-pass">自然</button>
                  <button type="button" class="review-btn fail" id="natural-fail">不自然</button>
                </div>
              </div>
              <div class="criterion-row">
                <div class="criterion-label">轨迹描述是否专业</div>
                <div class="status-row">
                  <button type="button" class="review-btn pass" id="professional-pass">专业</button>
                  <button type="button" class="review-btn fail" id="professional-fail">不专业</button>
                </div>
              </div>
            </div>
          </div>
          <div class="section notes-section">
            <h3>备注</h3>
            <textarea id="step-note" placeholder="其他轨迹内容中暴露的问题"></textarea>
          </div>
        </div>
        <div class="section" id="evidence-media-section">
          <h3>Evidence 图像 / key_region</h3>
          <div class="criterion-row">
            <div class="criterion-label">图/表是否与轨迹对应</div>
            <div class="status-row">
              <button type="button" class="review-btn pass" id="ref-match-pass">对应</button>
              <button type="button" class="review-btn fail" id="ref-match-fail">不对应</button>
            </div>
          </div>
          <div class="criterion-row">
            <div class="criterion-label">key_region 是否正确</div>
            <div class="status-row">
              <button type="button" class="review-btn pass" id="bbox-pass">正确</button>
              <button type="button" class="review-btn fail" id="bbox-fail">不正确</button>
            </div>
          </div>
          <div id="reference-media-list"></div>
        </div>
        <div class="section" id="final-answer-section">
          <h3>标准答案 / 最终结论</h3>
          <div class="answer-text" id="final-answer-text"></div>
          <div class="kv-row" style="margin-top:12px">
            <div class="kv-key">final claim</div>
            <div class="kv-value" id="final-claim-text"></div>
          </div>
          <div class="criterion-group">
            <div class="criterion-row">
              <div class="criterion-label">最终答案表达了 final claim</div>
              <div class="status-row">
                <button type="button" class="review-btn pass" id="final-answer-pass">表达了</button>
                <button type="button" class="review-btn fail" id="final-answer-fail">未表达</button>
              </div>
            </div>
            <div class="criterion-row">
              <div class="criterion-label">当前题目是否适配这个答案</div>
              <div class="status-row">
                <button type="button" class="review-btn pass" id="question-fit-pass">适配</button>
                <button type="button" class="review-btn fail" id="question-fit-fail">不适配</button>
              </div>
            </div>
          </div>
          <textarea id="final-answer-note" placeholder="如果最终答案没有准确表达 final claim，在这里记录原因。"></textarea>
        </div>
      </div>
    </section>
  </main>
  <script type="application/json" id="review-payload">__PAYLOAD__</script>
  <script>
    (function () {
      const raw = document.getElementById('review-payload').textContent;
      const payload = JSON.parse(raw);
      const meta = payload.meta || {};
      const steps = Array.isArray(payload.steps) ? payload.steps : [];
      const graph = payload.graph || {};
      const visPayload = graph.vis_payload || { nodes: [], edges: [] };
      const reviewNodes = Array.isArray(graph.review_nodes) ? graph.review_nodes : [];
      const reviewEdges = Array.isArray(graph.review_edges) ? graph.review_edges : [];
      const baseVisibleTypes = new Set(['figure_ref', 'table_ref', 'established_basis']);
      const reviewState = {
        source_path: meta.source_path || '',
        article_id: meta.article_id || '',
        discipline: meta.discipline || '',
        candidate_id: meta.candidate_id || '',
        final_answer_status: 'pending',
        question_fit_status: 'pending',
        final_answer_note: '',
        steps: {},
      };

      const stepListEl = document.getElementById('step-list');
      const stepDetailEl = document.getElementById('step-detail');
      const referenceMediaListEl = document.getElementById('reference-media-list');
      const evidenceMediaSectionEl = document.getElementById('evidence-media-section');
      const finalAnswerSectionEl = document.getElementById('final-answer-section');
      const detailWrapEl = document.querySelector('.detail-wrap');
      const noteEl = document.getElementById('step-note');
      const trajectoryMatchPassEl = document.getElementById('trajectory-match-pass');
      const trajectoryMatchFailEl = document.getElementById('trajectory-match-fail');
      const naturalPassEl = document.getElementById('natural-pass');
      const naturalFailEl = document.getElementById('natural-fail');
      const professionalPassEl = document.getElementById('professional-pass');
      const professionalFailEl = document.getElementById('professional-fail');
      const refMatchPassEl = document.getElementById('ref-match-pass');
      const refMatchFailEl = document.getElementById('ref-match-fail');
      const bboxPassEl = document.getElementById('bbox-pass');
      const bboxFailEl = document.getElementById('bbox-fail');
      const finalAnswerPassEl = document.getElementById('final-answer-pass');
      const finalAnswerFailEl = document.getElementById('final-answer-fail');
      const questionFitPassEl = document.getElementById('question-fit-pass');
      const questionFitFailEl = document.getElementById('question-fit-fail');
      const finalAnswerNoteEl = document.getElementById('final-answer-note');
      const questionTextEl = document.getElementById('question-text');
      const finalClaimTextEl = document.getElementById('final-claim-text');
      const finalAnswerTextEl = document.getElementById('final-answer-text');
      finalAnswerTextEl.textContent = meta.final_answer || '（无标准答案）';
      questionTextEl.textContent = meta.question || '（无题目）';
      finalClaimTextEl.textContent = meta.final_claim_text || '（无 final claim）';

      steps.forEach(function (step) {
        reviewState.steps[String(step.step)] = {
          step: step.step,
          status: 'pending',
          passed: false,
          note: '',
          passed_node_ids: [],
          passed_edge_ids: [],
          trajectory_match_status: 'pending',
          natural_status: 'pending',
          professional_status: 'pending',
          ref_match_status: 'pending',
          bbox_status: 'pending',
          linked_edge_ids: Array.isArray(step.linked_edge_ids) ? step.linked_edge_ids.slice() : [],
          derived_node_id: step.derived_node_id || '',
        };
      });

      function storageKey() {
        const source = reviewState.source_path || (reviewState.article_id + '/' + reviewState.candidate_id);
        return 'trajectory_rubric_review_state::' + source;
      }

      function loadSavedState() {
        try {
          const rawSaved = window.localStorage.getItem(storageKey());
          if (!rawSaved) return;
          const saved = JSON.parse(rawSaved);
          if (!saved || typeof saved !== 'object') return;
          reviewState.final_answer_status = saved.final_answer_status || reviewState.final_answer_status;
          reviewState.question_fit_status = saved.question_fit_status || reviewState.question_fit_status;
          reviewState.final_answer_note = saved.final_answer_note || '';
          Object.keys(saved.steps || {}).forEach(function (stepId) {
            if (!reviewState.steps[stepId]) return;
            Object.assign(reviewState.steps[stepId], saved.steps[stepId]);
          });
        } catch (error) {
          console.warn('Failed to load saved review state.', error);
        }
      }

      function persistReviewState() {
        try {
          window.localStorage.setItem(storageKey(), JSON.stringify({
            final_answer_status: reviewState.final_answer_status,
            question_fit_status: reviewState.question_fit_status,
            final_answer_note: reviewState.final_answer_note || '',
            steps: reviewState.steps,
          }));
        } catch (error) {
          console.warn('Failed to save review state.', error);
        }
      }

      loadSavedState();
      finalAnswerNoteEl.value = reviewState.final_answer_note || '';

      const baseNodeSet = new Set(
        reviewNodes
          .filter(function (node) { return baseVisibleTypes.has(String(node.type || '').toLowerCase()); })
          .map(function (node) { return node.id; })
      );
      const passedNodeSet = new Set(baseNodeSet);
      const passedEdgeSet = new Set();

      const nodeDataSet = new vis.DataSet(visPayload.nodes || []);
      const edgeDataSet = new vis.DataSet(visPayload.edges || []);
      const network = new vis.Network(
        document.getElementById('graph-net'),
        { nodes: nodeDataSet, edges: edgeDataSet },
        {
          nodes: { shape: 'dot', size: 16, font: { color: '#dfe5ef', size: 11 } },
          edges: {
            arrows: { to: { enabled: true, scaleFactor: 0.85 } },
            font: { color: '#8f99ad', size: 10, strokeWidth: 0 },
            smooth: { type: 'cubicBezier', forceDirection: 'vertical', roundness: 0.06 }
          },
          layout: {
            hierarchical: {
              direction: 'UD',
              sortMethod: 'directed',
              nodeSpacing: 145,
              levelSeparation: 115,
              treeSpacing: 120
            }
          },
          physics: false,
          interaction: { hover: true, navigationButtons: true, keyboard: true, tooltipDelay: 70 }
        }
      );

      const visNodeById = {};
      (visPayload.nodes || []).forEach(function (node) { visNodeById[node.id] = node; });
      const edgeIdByPair = {};
      (visPayload.edges || []).forEach(function (edge) {
        edgeIdByPair[String(edge.from) + '__' + String(edge.to)] = String(edge.id);
      });

      function escapeHtml(text) {
        return String(text || '')
          .replace(/&/g, '&amp;')
          .replace(/</g, '&lt;')
          .replace(/>/g, '&gt;')
          .replace(/"/g, '&quot;');
      }

      function defaultNodeColor(node) {
        const original = visNodeById[node.id] || {};
        if (baseVisibleTypes.has(String(node.type || '').toLowerCase())) {
          return { background: '#d7b56d', border: '#f0d289', highlight: { background: '#e5c980', border: '#f0d289' } };
        }
        const fallback = original.color;
        if (typeof fallback === 'string') {
          return { background: '#3d4656', border: '#677386', highlight: { background: '#556074', border: '#7b88a0' } };
        }
        return { background: '#3d4656', border: '#677386', highlight: { background: '#556074', border: '#7b88a0' } };
      }

      function applyGraphState() {
        try {
          reviewNodes.forEach(function (node) {
            const passed = passedNodeSet.has(node.id);
            nodeDataSet.update({
              id: node.id,
              color: passed
                ? { background: '#47c07d', border: '#9df3c0', highlight: { background: '#59cc88', border: '#a7f2c8' } }
                : defaultNodeColor(node),
              borderWidth: passed ? 3 : 1.5,
            });
          });

          reviewEdges.forEach(function (edge) {
            const visEdgeId = edgeIdByPair[String(edge.source) + '__' + String(edge.target)];
            if (!visEdgeId) return;
            const passed = passedEdgeSet.has(edge.id);
            edgeDataSet.update({
              id: visEdgeId,
              color: passed
                ? { color: '#47c07d', highlight: '#8de1ae', inherit: false }
                : { color: '#556173', highlight: '#6c7a90', inherit: false },
              width: passed ? 3 : 1.4,
              dashes: passed ? false : [6, 6],
            });
          });
        } catch (error) {
          console.warn('Graph state update failed; form review state is still preserved.', error);
        }

      }

      function refreshPassedSets() {
        passedNodeSet.clear();
        baseNodeSet.forEach(function (id) { passedNodeSet.add(id); });
        passedEdgeSet.clear();
        Object.values(reviewState.steps).forEach(function (item) {
          if (item.status !== 'pass') return;
          (item.passed_node_ids || []).forEach(function (id) { passedNodeSet.add(id); });
          (item.passed_edge_ids || []).forEach(function (id) { passedEdgeSet.add(id); });
        });
      }

      function stepState(step) {
        return reviewState.steps[String(step.step)];
      }

      function dependencyReady(stepId) {
        const dep = reviewState.steps[String(stepId)];
        return Boolean(dep && dep.passed);
      }

      function isEvidenceStep(step) {
        return String(step.derived_node_type || '').toLowerCase() === 'evidence';
      }

      function isFinalStep(step) {
        return String(step.step_kind || '').toLowerCase() === 'final_claim';
      }

      function isStepReviewed(step) {
        const state = stepState(step);
        if (!state) return false;
        if (state.trajectory_match_status === 'pending') return false;
        if (state.natural_status === 'pending' || state.professional_status === 'pending') return false;
        if (isEvidenceStep(step) && (state.ref_match_status === 'pending' || state.bbox_status === 'pending')) return false;
        if (isFinalStep(step) && (reviewState.final_answer_status === 'pending' || reviewState.question_fit_status === 'pending')) return false;
        return true;
      }

      function criterionPassed(step) {
        const state = stepState(step);
        if (!state || !isStepReviewed(step)) return false;
        if (state.trajectory_match_status !== 'pass') return false;
        if (state.natural_status !== 'pass' || state.professional_status !== 'pass') return false;
        if (isEvidenceStep(step) && (state.ref_match_status !== 'pass' || state.bbox_status !== 'pass')) return false;
        if (isFinalStep(step) && (reviewState.final_answer_status !== 'pass' || reviewState.question_fit_status !== 'pass')) return false;
        return true;
      }

      function updateStepStatus(step) {
        const state = stepState(step);
        if (!state) return;
        const reviewed = isStepReviewed(step);
        const passed = criterionPassed(step);
        state.status = reviewed ? (passed ? 'pass' : 'fail') : 'pending';
        state.passed = passed;
      }

      function activateStepCard(stepIndex) {
        Array.prototype.forEach.call(stepListEl.querySelectorAll('.step-card'), function (card) {
          card.classList.toggle('active', Number(card.getAttribute('data-step-index')) === stepIndex);
        });
      }

      function renderStepList() {
        stepListEl.innerHTML = steps.map(function (step, index) {
          const state = stepState(step);
          updateStepStatus(step);
          const reviewed = state.status !== 'pending';
          const passed = state.status === 'pass';
          const statusClass = reviewed ? 'reviewed' : '';
          const statusLabel = reviewed ? '已评' : '未评';
          return ''
            + '<div class="step-card ' + statusClass + '" data-step-index="' + index + '">'
            +   '<div class="step-card-head">'
            +     '<span class="step-index">Step ' + escapeHtml(step.step) + '</span>'
            +     '<span class="step-kind">' + escapeHtml(step.step_kind || step.derived_node_type || '') + '</span>'
            +     '<span class="step-state ' + (reviewed ? 'reviewed' : '') + '">' + escapeHtml(statusLabel) + '</span>'
            +   '</div>'
            + '</div>';
        }).join('');
      }

      function renderReferenceMedia(step) {
        const items = Array.isArray(step.reference_items) ? step.reference_items : [];
        const keyRegion = Array.isArray(step.key_region) ? step.key_region : [];
        if (!items.length) {
          referenceMediaListEl.innerHTML = '<div class="empty">当前 step 没有可展示的 ref 图像。</div>';
          return;
        }
        referenceMediaListEl.innerHTML = items.map(function (item, index) {
          const overlay = keyRegion.length === 4
            ? '<svg viewBox="0 0 100 100" preserveAspectRatio="none"><rect class="bbox-rect" x="'
              + String(keyRegion[0] * 100) + '" y="' + String(keyRegion[1] * 100) + '" width="'
              + String((keyRegion[2] - keyRegion[0]) * 100) + '" height="'
              + String((keyRegion[3] - keyRegion[1]) * 100) + '"></rect></svg>'
            : '';
          const note = index === 0 && keyRegion.length === 4
            ? '<div class="media-caption">gold key_region: [' + keyRegion.join(', ') + ']</div>'
            : '<div class="media-caption">未提供 key_region。</div>';
          return ''
            + '<div class="media-card">'
            +   '<div class="media-head">' + escapeHtml(item.label || item.reference_id || '')
            +     '<div class="media-caption">' + escapeHtml(item.caption_text || '') + '</div>'
            +   '</div>'
            +   '<div class="media-stage">'
            +     '<img src="' + escapeHtml(item.image_url || '') + '" alt="' + escapeHtml(item.label || item.reference_id || '') + '"/>'
            +     overlay
            +   '</div>'
            +   note
            + '</div>';
        }).join('');
      }

      function renderStepDetail(step) {
        const nodeLabel = String(step.derived_node_label || '').trim();
        const goldStatement = String(step.derived_statement || '').trim();
        const showNodeLabel = nodeLabel && nodeLabel !== goldStatement;
        stepDetailEl.innerHTML = ''
          + '<div class="kv-row"><div class="kv-key">轨迹内容</div><div class="kv-value">'
          + escapeHtml(step.standard_summary || step.display_summary || goldStatement || '') + '</div></div>'
          + (showNodeLabel
            ? '<div class="kv-row"><div class="kv-key">真实节点内容</div><div class="kv-value">'
              + escapeHtml(nodeLabel) + '</div></div>'
            : '')
          + '<div class="kv-row"><div class="kv-key">gold statement</div><div class="kv-value">'
          + escapeHtml(goldStatement || nodeLabel || '') + '</div></div>';
      }

      function markStepVisual(stepIndex) {
        activateStepCard(stepIndex);
        const step = steps[stepIndex];
        const state = stepState(step);
        const isEvidence = isEvidenceStep(step);
        const isFinal = isFinalStep(step);
        trajectoryMatchPassEl.classList.toggle('active', state.trajectory_match_status === 'pass');
        trajectoryMatchFailEl.classList.toggle('active', state.trajectory_match_status === 'fail');
        naturalPassEl.classList.toggle('active', state.natural_status === 'pass');
        naturalFailEl.classList.toggle('active', state.natural_status === 'fail');
        professionalPassEl.classList.toggle('active', state.professional_status === 'pass');
        professionalFailEl.classList.toggle('active', state.professional_status === 'fail');
        noteEl.value = state.note || '';
        refMatchPassEl.classList.toggle('active', state.ref_match_status === 'pass');
        refMatchFailEl.classList.toggle('active', state.ref_match_status === 'fail');
        bboxPassEl.classList.toggle('active', state.bbox_status === 'pass');
        bboxFailEl.classList.toggle('active', state.bbox_status === 'fail');
        finalAnswerPassEl.classList.toggle('active', reviewState.final_answer_status === 'pass');
        finalAnswerFailEl.classList.toggle('active', reviewState.final_answer_status === 'fail');
        questionFitPassEl.classList.toggle('active', reviewState.question_fit_status === 'pass');
        questionFitFailEl.classList.toggle('active', reviewState.question_fit_status === 'fail');
        finalAnswerNoteEl.value = reviewState.final_answer_note || '';
        evidenceMediaSectionEl.style.display = isEvidence ? '' : 'none';
        finalAnswerSectionEl.style.display = isFinal ? '' : 'none';
        detailWrapEl.classList.toggle('evidence-focus', isEvidence);
        renderStepDetail(step);
        if (isEvidence) {
          renderReferenceMedia(step);
        }
      }

      let activeStepIndex = 0;

      function syncCurrentStateFromInputs() {
        const step = steps[activeStepIndex];
        const state = stepState(step);
        state.note = noteEl.value;
      }

      function recomputeStepPass(step) {
        const state = stepState(step);
        updateStepStatus(step);
        if (!state.passed) {
          state.passed_node_ids = [];
          state.passed_edge_ids = [];
          return;
        }
        const nodeIds = [];
        if (step.derived_node_id) {
          nodeIds.push(step.derived_node_id);
        }
        const edgeIds = [];
        const dependencies = Array.isArray(step.dependency_step_ids) ? step.dependency_step_ids : [];
        const allDependenciesReady = dependencies.every(dependencyReady);
        if (allDependenciesReady) {
          (state.linked_edge_ids || []).forEach(function (edgeId) { edgeIds.push(edgeId); });
        }
        state.passed_node_ids = nodeIds;
        state.passed_edge_ids = edgeIds;
      }

      function recomputeAll() {
        steps.forEach(function (step) { recomputeStepPass(step); });
        refreshPassedSets();
        renderStepList();
        markStepVisual(activeStepIndex);
        applyGraphState();
        persistReviewState();
        notifyParentReviewStatus();
      }

      function setStepCriterionStatus(key, status) {
        syncCurrentStateFromInputs();
        const step = steps[activeStepIndex];
        const state = stepState(step);
        const field = key === 'trajectory'
          ? 'trajectory_match_status'
          : (key === 'natural' ? 'natural_status' : 'professional_status');
        state[field] = state[field] === status ? 'pending' : status;
        recomputeAll();
      }

      function setCriterionStatus(key, status) {
        syncCurrentStateFromInputs();
        const step = steps[activeStepIndex];
        const state = stepState(step);
        const field = key === 'ref' ? 'ref_match_status' : 'bbox_status';
        state[field] = state[field] === status ? 'pending' : status;
        recomputeAll();
      }

      function setFinalCriterionStatus(key, status) {
        syncCurrentStateFromInputs();
        const field = key === 'answer' ? 'final_answer_status' : 'question_fit_status';
        reviewState[field] = reviewState[field] === status ? 'pending' : status;
        recomputeAll();
      }

      stepListEl.addEventListener('click', function (event) {
        const card = event.target.closest('.step-card');
        if (!card) return;
        syncCurrentStateFromInputs();
        activeStepIndex = Number(card.getAttribute('data-step-index')) || 0;
        markStepVisual(activeStepIndex);
      });

      trajectoryMatchPassEl.addEventListener('click', function () {
        setStepCriterionStatus('trajectory', 'pass');
      });

      trajectoryMatchFailEl.addEventListener('click', function () {
        setStepCriterionStatus('trajectory', 'fail');
      });

      naturalPassEl.addEventListener('click', function () {
        setStepCriterionStatus('natural', 'pass');
      });

      naturalFailEl.addEventListener('click', function () {
        setStepCriterionStatus('natural', 'fail');
      });

      professionalPassEl.addEventListener('click', function () {
        setStepCriterionStatus('professional', 'pass');
      });

      professionalFailEl.addEventListener('click', function () {
        setStepCriterionStatus('professional', 'fail');
      });

      noteEl.addEventListener('input', function () {
        syncCurrentStateFromInputs();
        persistReviewState();
        notifyParentReviewStatus();
      });

      refMatchPassEl.addEventListener('click', function () {
        setCriterionStatus('ref', 'pass');
      });

      refMatchFailEl.addEventListener('click', function () {
        setCriterionStatus('ref', 'fail');
      });

      bboxPassEl.addEventListener('click', function () {
        setCriterionStatus('bbox', 'pass');
      });

      bboxFailEl.addEventListener('click', function () {
        setCriterionStatus('bbox', 'fail');
      });

      finalAnswerPassEl.addEventListener('click', function () {
        setFinalCriterionStatus('answer', 'pass');
      });

      finalAnswerFailEl.addEventListener('click', function () {
        setFinalCriterionStatus('answer', 'fail');
      });

      questionFitPassEl.addEventListener('click', function () {
        setFinalCriterionStatus('question', 'pass');
      });

      questionFitFailEl.addEventListener('click', function () {
        setFinalCriterionStatus('question', 'fail');
      });

      finalAnswerNoteEl.addEventListener('input', function () {
        reviewState.final_answer_note = finalAnswerNoteEl.value;
        persistReviewState();
        notifyParentReviewStatus();
      });

      function buildReviewOutput() {
        syncCurrentStateFromInputs();
        reviewState.final_answer_note = finalAnswerNoteEl.value || reviewState.final_answer_note || '';
        steps.forEach(function (step) { recomputeStepPass(step); });
        refreshPassedSets();
        const reviewedStepCount = steps.filter(function (step) { return isStepReviewed(step); }).length;
        return {
          review_schema: 'trajectory_rubric_review_v2',
          source_path: reviewState.source_path,
          article_id: reviewState.article_id,
          discipline: reviewState.discipline,
          candidate_id: reviewState.candidate_id,
          review_complete: reviewedStepCount === steps.length,
          reviewed_step_count: reviewedStepCount,
          total_step_count: steps.length,
          final_answer_status: reviewState.final_answer_status || 'pending',
          final_answer_pass: reviewState.final_answer_status === 'pass',
          question_fit_status: reviewState.question_fit_status || 'pending',
          question_fit_pass: reviewState.question_fit_status === 'pass',
          final_answer_note: reviewState.final_answer_note || '',
          question_text: meta.question || '',
          final_answer_text: meta.final_answer || '',
          final_claim_id: meta.final_claim_id || '',
          final_claim_text: meta.final_claim_text || '',
          passed_node_ids: Array.from(passedNodeSet),
          passed_edge_ids: Array.from(passedEdgeSet),
          steps: steps.map(function (step) {
            const state = stepState(step);
            return {
              step: step.step,
              step_kind: step.step_kind,
              derived_node_id: step.derived_node_id,
              status: state.status || 'pending',
              passed: state.status === 'pass',
              note: state.note || '',
              passed_node_ids: state.passed_node_ids || [],
              passed_edge_ids: state.passed_edge_ids || [],
              trajectory_match_status: state.trajectory_match_status || 'pending',
              natural_status: state.natural_status || 'pending',
              professional_status: state.professional_status || 'pending',
              trajectory_match_pass: state.trajectory_match_status === 'pass',
              natural_pass: state.natural_status === 'pass',
              professional_pass: state.professional_status === 'pass',
              ref_match_status: state.ref_match_status || 'pending',
              bbox_status: state.bbox_status || 'pending',
              ref_match_pass: state.ref_match_status === 'pass',
              bbox_pass: state.bbox_status === 'pass',
              source_reference_ids: step.source_reference_ids || [],
              dependency_step_ids: step.dependency_step_ids || [],
            };
          }),
        };
      }

      window.getTrajectoryRubricReviewOutput = buildReviewOutput;
      window.flushTrajectoryRubricReviewState = function () {
        syncCurrentStateFromInputs();
        reviewState.final_answer_note = finalAnswerNoteEl.value || '';
        recomputeAll();
        return buildReviewOutput();
      };
      function notifyParentReviewStatus() {
        try {
          const output = buildReviewOutput();
          window.parent.postMessage({
            type: 'trajectory_rubric_review_status',
            article_id: output.article_id || '',
            candidate_id: output.candidate_id || '',
            review_complete: Boolean(output.review_complete),
            reviewed_step_count: Number(output.reviewed_step_count || 0),
            total_step_count: Number(output.total_step_count || 0),
          }, '*');
        } catch (error) {
          console.warn('Failed to notify parent review status.', error);
        }
      }
      window.addEventListener('message', function (event) {
        const data = event.data;
        if (!data || data.type !== 'trajectory_rubric_review_export_request') return;
        let response;
        try {
          response = {
            type: 'trajectory_rubric_review_export_response',
            requestId: data.requestId || '',
            payload: window.flushTrajectoryRubricReviewState(),
          };
        } catch (error) {
          response = {
            type: 'trajectory_rubric_review_export_response',
            requestId: data.requestId || '',
            error: String(error),
          };
        }
        try {
          event.source.postMessage(response, '*');
        } catch (error) {
          try {
            window.parent.postMessage(response, '*');
          } catch (innerError) {
            console.warn('Failed to post export response.', innerError);
          }
        }
      });

      renderStepList();
      recomputeAll();
      network.once('stabilizationIterationsDone', function () {
        try { network.fit({ padding: 28, animation: { duration: 160, easingFunction: 'easeInOutQuad' } }); } catch (e) {}
      });
      setTimeout(function () {
        try { network.fit({ padding: 28 }); } catch (e) {}
      }, 120);
    })();
  </script>
</body>
</html>
"""


def write_trajectory_rubric_review_html(
    qa_input: dict[str, Any] | Path | str,
    out_html: Path | str,
) -> Path:
    data, qa_path = _read_qa_input(qa_input)
    if not isinstance(data, dict):
        raise ValueError("QA 数据必须是 JSON 对象")

    review_payload = _review_payload(data, qa_path=qa_path)
    out_path = Path(out_html).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis_src = ensure_local_vis_asset(out_path.parent)

    payload_text = script_json(review_payload)

    meta = review_payload["meta"]
    meta_text = " · ".join(
        item
        for item in [
            str(meta.get("article_id") or "").strip(),
            str(meta.get("discipline") or "").strip(),
            str(meta.get("candidate_id") or "").strip(),
            str(meta.get("source_path") or "").strip(),
        ]
        if item
    )

    html_text = (
        _HTML_TEMPLATE
        .replace("__VIS_NETWORK_SRC__", html.escape(vis_src))
        .replace("__PAYLOAD__", payload_text)
        .replace("__META_TEXT__", html.escape(meta_text or "multihop_qa_output.json"))
    )
    out_path.write_text(html_text, encoding="utf-8")
    return out_path


__all__ = ["write_trajectory_rubric_review_html"]
