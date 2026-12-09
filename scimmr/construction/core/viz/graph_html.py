"""Render argument KG as a self-contained HTML (vis-network, legend, distinct edge colors)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).with_name("static")
_LOCAL_VIS_ASSET_NAME = "vis-network.local.js"

# 节点：色相拉开，避免与下方边色板撞车（边以青绿/洋红/琥珀/靛紫系为主）。
_TYPE_COLOR: dict[str, str] = {
    "claim": "#E53935",
    "evidence": "#1E88E5",
    "figure_ref": "#FB8C00",
    "table_ref": "#FF7043",
    "established_basis": "#C0CA33",
    "background": "#78909C",
    "method": "#8E24AA",
    "definition": "#43A047",
    "limitation": "#D81B60",
    "other": "#546E7A",
    "model": "#FDD835",
    "module": "#00ACC1",
    "dataset": "#3949AB",
    "benchmark": "#6D4C41",
    "task": "#7CB342",
    "metric": "#EC407A",
    "component": "#5C6BC0",
    "baseline": "#FFB300",
    "ablation": "#00897B",
}

_NODE_TYPE_LABEL_ZH: dict[str, str] = {
    "claim": "论点",
    "evidence": "论据",
    "figure_ref": "图表/子图",
    "table_ref": "表格引用",
    "established_basis": "公认依据",
    "background": "背景",
    "method": "方法",
    "definition": "定义",
    "limitation": "局限",
    "other": "其他",
    "model": "模型",
    "module": "模块",
    "dataset": "数据集",
    "benchmark": "基准",
    "task": "任务",
    "metric": "指标",
    "component": "组件",
    "baseline": "基线",
    "ablation": "消融",
}

# 边：与节点色板刻意错开（偏青柠/洋红/琥珀/电紫等）。
_EDGE_TYPE_COLOR: dict[str, str] = {
    "supported_by": "#00E5CC",
    "proven_by": "#FF4081",
    "supports": "#69F0AE",
    "contradicts": "#FF5252",
    "derived_from": "#B388FF",
    "illustrates": "#FFEA00",
    "illustrated_by": "#448AFF",
    "uses_method": "#EA80FC",
    "part_of": "#18FFFF",
    "__missing_type__": "#90A4AE",
}

_EDGE_TYPE_LABEL_ZH: dict[str, str] = {
    "supported_by": "由…支持（自上而下：论点→论据/子论点）",
    "proven_by": "证明来源（自上而下：论据→图/表/公认）",
    "supports": "支持",
    "contradicts": "矛盾/对立",
    "derived_from": "衍生自",
    "illustrates": "图示（图→内容）",
    "illustrated_by": "图示于（内容→图）",
    "uses_method": "使用方法",
    "part_of": "部分—整体",
    "__missing_type__": "（未标注类型）",
}

# 未在表中的边类型：稳定哈希选色，与节点主色尽量区分。
# 可视化「底层」：图引用、表引用、公认依据（自下而上叠层时的 level 最大 = 屏幕最下）
_REF_BOTTOM_TYPES: frozenset[str] = frozenset({"figure_ref", "table_ref", "established_basis"})

_EDGE_FALLBACK_COLORS: list[str] = [
    "#FF6E40",
    "#40C4FF",
    "#EEFF41",
    "#E040FB",
    "#64FFDA",
    "#FFAB40",
    "#7C4DFF",
    "#A7FFEB",
    "#FF80AB",
    "#82B1FF",
    "#CCFF90",
    "#FFD180",
]


def _lighter_hex(hex6: str, blend: float = 0.42) -> str:
    h = hex6.lstrip("#")
    if len(h) != 6:
        return hex6
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    r = min(255, int(r + (255 - r) * blend))
    g = min(255, int(g + (255 - g) * blend))
    b = min(255, int(b + (255 - b) * blend))
    return f"#{r:02x}{g:02x}{b:02x}"


def _edge_color_for_type(edge_type: str) -> str:
    t = (edge_type or "").strip().lower() or "__missing_type__"
    if t in _EDGE_TYPE_COLOR:
        return _EDGE_TYPE_COLOR[t]
    h = int(hashlib.md5(t.encode("utf-8")).hexdigest()[:8], 16)
    return _EDGE_FALLBACK_COLORS[h % len(_EDGE_FALLBACK_COLORS)]


def _edge_label(edge: dict[str, Any]) -> str:
    return str(edge.get("label", "") or edge.get("type", "") or "").strip()


def _edge_kind(edge: dict[str, Any]) -> str:
    return _edge_label(edge).lower()


def _node_color_for_type(node_type: str) -> str:
    t = (node_type or "").strip().lower() or "other"
    return _TYPE_COLOR.get(t, _TYPE_COLOR["other"])


def _find_main_claim_id(nodes_raw: list[Any]) -> str | None:
    """优先 ``claim_main``，否则取第一个 id 含 ``main`` 的 ``claim`` 节点。"""
    for n in nodes_raw:
        if not isinstance(n, dict):
            continue
        if str(n.get("type", "")).lower() != "claim":
            continue
        nid = str(n.get("id", "")).strip()
        if nid == "claim_main":
            return nid
    for n in nodes_raw:
        if not isinstance(n, dict):
            continue
        if str(n.get("type", "")).lower() != "claim":
            continue
        nid = str(n.get("id", "")).strip()
        if nid and "main" in nid.lower():
            return nid
    return None


def _node_order_index(nodes_raw: list[Any]) -> dict[str, int]:
    """JSON 中首次出现顺序，用于同层内稳定左右排序。"""
    out: dict[str, int] = {}
    for i, n in enumerate(nodes_raw):
        if not isinstance(n, dict):
            continue
        nid = str(n.get("id", "")).strip()
        if nid and nid not in out:
            out[nid] = i
    return out


def _node_type_by_id(nodes_raw: list[Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for n in nodes_raw:
        if not isinstance(n, dict):
            continue
        nid = str(n.get("id", "")).strip()
        if nid:
            out[nid] = str(n.get("type", "") or "other").strip().lower() or "other"
    return out


def _weakly_connected_components(
    node_ids: set[str], edges_raw: list[dict[str, Any]]
) -> list[set[str]]:
    adj: dict[str, set[str]] = {n: set() for n in node_ids}
    for e in edges_raw:
        s, t = e.get("source"), e.get("target")
        if not s or not t:
            continue
        s, t = str(s), str(t)
        if s not in adj or t not in adj:
            continue
        adj[s].add(t)
        adj[t].add(s)
    comps: list[set[str]] = []
    unseen = set(node_ids)
    while unseen:
        start = unseen.pop()
        stack = [start]
        comp: set[str] = {start}
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in comp:
                    comp.add(v)
                    unseen.discard(v)
                    stack.append(v)
        comps.append(comp)
    return comps


def _pick_component_root(
    comp: set[str],
    edges_raw: list[dict[str, Any]],
    types: dict[str, str],
    global_main_id: str | None,
    order_ix: dict[str, int],
) -> str:
    """
    分量内分层根：若含全局 ``claim_main`` 则用其；否则取「不被分量内其他论点指向」的论点（顶层论点），保证自上而下能覆盖常见树。
    """
    if global_main_id and global_main_id in comp:
        return global_main_id
    incoming_claim_to_claim: set[str] = set()
    for e in edges_raw:
        s, t = e.get("source"), e.get("target")
        if not s or not t:
            continue
        s, t = str(s), str(t)
        if s not in comp or t not in comp:
            continue
        et = _edge_kind(e)
        if et != "supported_by":
            continue
        if types.get(s) == "claim" and types.get(t) == "claim":
            incoming_claim_to_claim.add(t)
    tops = [n for n in comp if types.get(n) == "claim" and n not in incoming_claim_to_claim]
    if tops:
        tops.sort(key=lambda x: (order_ix.get(x, 10**9), x))
        return tops[0]
    claims = [n for n in comp if types.get(n) == "claim"]
    if claims:
        claims.sort(key=lambda x: (order_ix.get(x, 10**9), x))
        return claims[0]
    rest = sorted(comp, key=lambda x: (order_ix.get(x, 10**9), x))
    return rest[0] if rest else ""


def _top_seed_order(nid: str, types: dict[str, str], order_ix: dict[str, int]) -> tuple[int, int, str]:
    typ = types.get(nid, "other")
    pri = {
        "claim": 0,
        "evidence": 1,
        "figure_ref": 2,
        "table_ref": 2,
        "established_basis": 2,
    }.get(typ, 3)
    return (pri, order_ix.get(nid, 10**9), nid)


def _compute_layers_refs_bottom_up(
    comp: set[str],
    edges_raw: list[dict[str, Any]],
    types: dict[str, str],
    order_ix: dict[str, int],
) -> dict[str, int]:
    """
    为单个弱连通分量计算 level，保证可视化里所有边都满足 ``source`` 在上、``target`` 在下。

    对规范 argument graph，``claim -> evidence -> figure/table/basis`` 会自然得到
    “claim 上、evidence 中、ref 下”的层级；若分量内有环，则选稳定锚点打破环。
    """
    incoming: dict[str, int] = {nid: 0 for nid in comp}
    comp_edges: list[tuple[str, str]] = []
    for e in edges_raw:
        s, t = e.get("source"), e.get("target")
        if not s or not t:
            continue
        s, t = str(s), str(t)
        if s not in comp or t not in comp:
            continue
        comp_edges.append((s, t))
        incoming[t] = incoming.get(t, 0) + 1

    levels: dict[str, int] = {}
    roots = sorted(
        [nid for nid in comp if incoming.get(nid, 0) == 0],
        key=lambda nid: _top_seed_order(nid, types, order_ix),
    )
    if not roots:
        root = _pick_component_root(comp, edges_raw, types, None, order_ix)
        if root:
            roots = [root]
    for nid in roots:
        levels[nid] = 0

    def _relax_pass() -> bool:
        changed = False
        for s, t in comp_edges:
            if s not in levels:
                continue
            cand = levels[s] + 1
            if cand > levels.get(t, -1):
                levels[t] = cand
                changed = True
        return changed

    for _ in range(len(comp) + 8):
        if not _relax_pass():
            break

    while len(levels) < len(comp):
        pending = [nid for nid in comp if nid not in levels]
        if not pending:
            break
        anchor = min(pending, key=lambda nid: _top_seed_order(nid, types, order_ix))
        levels[anchor] = max(levels.values(), default=-1) + 1
        for _ in range(len(pending) + 4):
            if not _relax_pass():
                break

    return levels


def _merge_layers_refs_bottom(
    node_ids: set[str],
    edges_raw: list[dict[str, Any]],
    nodes_raw: list[Any],
    order_ix: dict[str, int],
) -> dict[str, int]:
    """默认可视化分层：各弱连通分量按边方向自上而下排布，保证箭头统一朝下。"""
    types = _node_type_by_id(nodes_raw)
    merged: dict[str, int] = {}
    for comp in _weakly_connected_components(node_ids, edges_raw):
        sub_edges = [
            e
            for e in edges_raw
            if str(e.get("source", "")) in comp and str(e.get("target", "")) in comp
        ]
        merged.update(_compute_layers_refs_bottom_up(comp, sub_edges, types, order_ix))
    return merged


def _compute_layers_from_main(
    node_ids: set[str],
    edges_raw: list[dict[str, Any]],
    root_id: str,
) -> dict[str, int]:
    """
    以给定 ``root_id`` 为顶（level 0，最上）在 ``node_ids`` 子集内向下排布（供全图主根或某弱连通分量本地根复用）。

    - ``supported_by``：JSON 中为 source(论点) → target(论据/子论点)；层级上 target 在 source **下一层**。
    - ``proven_by``：论据 → 图/表/公认；target 在 source **下一层**（与 JSON 一致，箭头已朝下）。
    """
    if root_id not in node_ids:
        return {}
    dist: dict[str, int] = {root_id: 0}
    n = len(node_ids)
    for _ in range(n + 6):
        for e in edges_raw:
            s, t = e.get("source"), e.get("target")
            if not s or not t:
                continue
            s, t = str(s), str(t)
            et = _edge_kind(e)
            if et == "supported_by":
                if s in dist:
                    cand = dist[s] + 1
                    if cand > dist.get(t, -1):
                        dist[t] = cand
            elif et == "proven_by":
                if s in dist:
                    cand = dist[s] + 1
                    if cand > dist.get(t, -1):
                        dist[t] = cand
    max_l = max(dist.values(), default=0)
    if max_l > max(80, n * 4):
        for k in list(dist.keys()):
            dist[k] = min(dist[k], max(80, n * 4))
    bottom = max(dist.values(), default=0) + 2
    reached_from_main = set(dist.keys())
    orphan_ids = node_ids - reached_from_main
    for nid in orphan_ids:
        dist[nid] = bottom
    # 与主论点不连通的子图原先全部落在同一 bottom，边会画成水平线；在子图内再按 supported_by / proven_by 拉开层级。
    if orphan_ids:
        o_n = len(orphan_ids)
        for _ in range(o_n + 10):
            for e in edges_raw:
                s, t = e.get("source"), e.get("target")
                if not s or not t:
                    continue
                s, t = str(s), str(t)
                if s not in orphan_ids and t not in orphan_ids:
                    continue
                et = _edge_kind(e)
                if et == "supported_by":
                    if s in dist and t in orphan_ids:
                        cand = dist[s] + 1
                        if cand > dist.get(t, -1):
                            dist[t] = cand
                elif et == "proven_by":
                    if s in dist and t in orphan_ids:
                        cand = dist[s] + 1
                        if cand > dist.get(t, -1):
                            dist[t] = cand
    for nid in node_ids:
        if nid not in dist:
            dist[nid] = bottom
    # 主树已赋层的节点（如 table2）与仅从 orphan 子图获得层级的论据之间若有 proven_by，上面 orphan 段因
    # ``t in orphan_ids`` 不会把 table 拉深，会出现「论据在更下层、表/依据在上层」→ 箭头朝上。此处对全图再松弛直至稳定。
    for _ in range(n + 24):
        changed = False
        for e in edges_raw:
            s, t = e.get("source"), e.get("target")
            if not s or not t:
                continue
            s, t = str(s), str(t)
            if s not in node_ids or t not in node_ids:
                continue
            et = _edge_kind(e)
            if et == "supported_by":
                if s in dist:
                    cand = dist[s] + 1
                    if cand > dist.get(t, -1):
                        dist[t] = cand
                        changed = True
            elif et == "proven_by":
                if s in dist:
                    cand = dist[s] + 1
                    if cand > dist.get(t, -1):
                        dist[t] = cand
                        changed = True
        if not changed:
            break
    return dist


def _dot_font_and_size(typ: str, *, is_main: bool) -> tuple[int, int]:
    """圆点节点：字号 + 圆点直径（画布上不铺开展示长文本，全文见 title 悬停）。"""
    t = (typ or "").strip().lower() or "other"
    if is_main:
        return 11, 22
    if t == "claim":
        return 10, 17
    if t == "evidence":
        return 9, 15
    if t in ("figure_ref", "table_ref", "established_basis"):
        return 9, 14
    return 9, 15


def _edge_rationale_from_raw(e: dict[str, Any]) -> str:
    r = e.get("rationale")
    if r is not None and str(r).strip():
        return str(r).strip()
    attrs = e.get("attributes")
    if isinstance(attrs, dict):
        ar = attrs.get("rationale")
        if ar is not None and str(ar).strip():
            return str(ar).strip()
    return ""


def _load_normalized(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("expected JSON object")

    if "article_id" in data and "nodes" in data:
        nodes_raw = data.get("nodes") or []
        edges_out: list[dict[str, Any]] = []
        for e in data.get("edges") or []:
            if not isinstance(e, dict):
                continue
            s, t = e.get("source"), e.get("target")
            if not s or not t:
                continue
            et = str(e.get("type", "") or "").strip()
            row: dict[str, Any] = {"source": str(s), "target": str(t), "label": et}
            rat = _edge_rationale_from_raw(e)
            if rat:
                row["rationale"] = rat
            edges_out.append(row)
        return list(nodes_raw), edges_out

    nodes_raw = data.get("nodes") or []
    edges_out = []
    for e in data.get("edges") or []:
        if not isinstance(e, dict):
            continue
        s, t = e.get("source"), e.get("target")
        if not s or not t:
            continue
        lab = str(e.get("label", "") or e.get("type", "") or "")
        row = {"source": str(s), "target": str(t), "label": lab}
        rat = _edge_rationale_from_raw(e)
        if rat:
            row["rationale"] = rat
        edges_out.append(row)
    return list(nodes_raw), edges_out


def _node_title(n: dict[str, Any]) -> str:
    parts: list[str] = []
    lid = str(n.get("label", "") or n.get("id", ""))
    if lid:
        parts.append(lid)
    typ = str(n.get("type", "") or "")
    if typ:
        parts.append(f"type: {typ}")
    srcs = n.get("sources")
    if isinstance(srcs, list) and srcs:
        figs = sorted(
            {str(s.get("figure_id", "")) for s in srcs if isinstance(s, dict) and s.get("figure_id")}
        )
        if figs:
            parts.append("figures: " + ",".join(figs))
    return "\n".join(parts) if parts else str(n.get("id", ""))


def build_vis_payload(nodes_raw: list[Any], edges_raw: list[dict[str, Any]], *, max_label: int) -> dict[str, Any]:
    vis_nodes: list[dict[str, Any]] = []
    seen: set[str] = set()
    node_type_counts: dict[str, int] = {}
    main_id = _find_main_claim_id(nodes_raw)
    order_ix = _node_order_index(nodes_raw)

    for n in nodes_raw:
        if not isinstance(n, dict):
            continue
        nid = str(n.get("id", "")).strip()
        if not nid or nid in seen:
            continue
        seen.add(nid)
        full = str(n.get("label", "") or nid)
        # 圆点布局：画布标签额外收紧，避免一行字拉得过宽（完整内容在悬停 title）
        dot_cap = min(max(8, int(max_label)), 28)
        short = full if len(full) <= dot_cap else full[: dot_cap - 1] + "…"
        typ = str(n.get("type", "") or "other").lower()
        if not typ:
            typ = "other"
        color = _node_color_for_type(typ)
        node_type_counts[typ] = node_type_counts.get(typ, 0) + 1
        is_main = bool(main_id and nid == main_id)
        fsize, nsize = _dot_font_and_size(typ, is_main=is_main)
        node_obj: dict[str, Any] = {
            "id": nid,
            "label": short,
            "title": _node_title(n),
            "color": color,
            "group": typ,
            "shape": "dot",
            "size": nsize,
            "font": {"size": fsize, "color": "#dfe3ec"},
        }
        if is_main:
            node_obj["color"] = {
                "background": color,
                "border": "#ffecb3",
                "highlight": {"background": _lighter_hex(color, 0.35), "border": "#ffe082"},
            }
            node_obj["borderWidth"] = 3
        vis_nodes.append(node_obj)

    if seen:
        layers = _merge_layers_refs_bottom(seen, edges_raw, nodes_raw, order_ix)
        for vn in vis_nodes:
            lev = layers.get(vn["id"])
            if lev is not None:
                vn["level"] = lev
        vis_nodes.sort(key=lambda x: (int(x.get("level", 0)), order_ix.get(x["id"], 10**9), x["id"]))

    vis_edges: list[dict[str, Any]] = []
    edge_type_counts: dict[str, int] = {}
    node_set = seen

    for i, e in enumerate(edges_raw):
        s, t = e["source"], e["target"]
        if s not in node_set or t not in node_set:
            continue
        lab_full = _edge_label(e)
        et_key = lab_full.lower() if lab_full else "__missing_type__"
        ec = _edge_color_for_type(et_key)
        edge_type_counts[et_key] = edge_type_counts.get(et_key, 0) + 1
        rat = str(e.get("rationale", "") or "").strip()
        edge_title = lab_full + (f"\n{rat}" if rat else "")
        vis_from, vis_to = (s, t)
        vis_label = lab_full[:40] + ("…" if len(lab_full) > 40 else "")
        vis_edges.append(
            {
                "id": f"e{i}",
                "from": vis_from,
                "to": vis_to,
                "label": vis_label,
                "title": edge_title,
                "arrows": "to",
                "color": {
                    "color": ec,
                    "highlight": _lighter_hex(ec, 0.5),
                    "inherit": False,
                },
                "width": 2,
            }
        )

    legend_nodes: list[dict[str, Any]] = []
    for typ, cnt in sorted(node_type_counts.items(), key=lambda x: (-x[1], x[0])):
        legend_nodes.append(
            {
                "type": typ,
                "label": _NODE_TYPE_LABEL_ZH.get(typ, typ),
                "color": _node_color_for_type(typ),
                "count": cnt,
            }
        )

    legend_edges: list[dict[str, Any]] = []
    for et, cnt in sorted(edge_type_counts.items(), key=lambda x: (-x[1], x[0])):
        legend_edges.append(
            {
                "type": et,
                "label": _EDGE_TYPE_LABEL_ZH.get(et, et),
                "color": _edge_color_for_type(et),
                "count": cnt,
            }
        )

    layered_ok = bool(seen and any("level" in vn for vn in vis_nodes))
    return {
        "nodes": vis_nodes,
        "edges": vis_edges,
        "legend": {"nodes": legend_nodes, "edges": legend_edges},
        "viz_meta": {
            "layered": layered_ok,
            "main_claim_id": main_id if main_id and main_id in seen else None,
            "layering": "all_edges_down",
        },
    }


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Argument KG</title>
  <script type="text/javascript" src="__VIS_NETWORK_SRC__"></script>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", "PingFang SC", "Hiragino Sans GB", system-ui, sans-serif;
      background: radial-gradient(1200px 800px at 12% 0%, #1e2430 0%, #12141a 45%, #0d0e12 100%);
      color: #e8eaf0;
    }
    #bar {
      padding: 12px 18px;
      background: linear-gradient(180deg, rgba(38, 42, 54, 0.98) 0%, rgba(28, 30, 38, 0.95) 100%);
      border-bottom: 1px solid rgba(120, 132, 156, 0.22);
      font-size: 13px;
      letter-spacing: 0.01em;
    }
    #net {
      width: 100vw;
      height: calc(100vh - 50px);
      background:
        linear-gradient(rgba(90, 104, 130, 0.06) 1px, transparent 1px),
        linear-gradient(90deg, rgba(90, 104, 130, 0.06) 1px, transparent 1px);
      background-size: 28px 28px;
      background-color: #0f1116;
    }
    code { color: #9cdcfe; }
    #legend {
      position: fixed;
      right: 12px;
      bottom: 12px;
      max-width: min(360px, 92vw);
      max-height: min(52vh, 420px);
      overflow: auto;
      padding: 12px 14px;
      background: rgba(30, 30, 36, 0.94);
      border: 1px solid #444;
      border-radius: 10px;
      font-size: 12px;
      line-height: 1.35;
      box-shadow: 0 6px 24px rgba(0,0,0,0.45);
      z-index: 20;
    }
    #legend .leg-h { font-weight: 600; margin: 10px 0 6px; color: #b8c5d6; font-size: 11px; letter-spacing: 0.04em; }
    #legend .leg-h:first-child { margin-top: 0; }
    #legend .leg-row {
      display: flex;
      align-items: center;
      gap: 8px;
      margin: 4px 0;
      padding: 2px 0;
    }
    #legend .swatch-node {
      width: 14px;
      height: 14px;
      border-radius: 50%;
      flex-shrink: 0;
      border: 1px solid rgba(255,255,255,0.25);
    }
    #legend .swatch-edge {
      width: 22px;
      height: 4px;
      border-radius: 2px;
      flex-shrink: 0;
    }
    #legend .leg-meta { color: #8a95a3; font-size: 10px; margin-left: 2px; }
    #legend .leg-code { color: #7eb6ff; font-size: 10px; }
    .vis-tooltip {
      position: absolute;
      max-width: min(420px, 48vw);
      padding: 10px 12px;
      background: rgba(17, 21, 29, 0.97);
      border: 1px solid rgba(126, 182, 255, 0.32);
      border-radius: 10px;
      color: #dfe7f3;
      font-size: 12px;
      line-height: 1.5;
      white-space: pre-wrap;
      word-break: break-word;
      box-shadow: 0 6px 24px rgba(0,0,0,0.38);
      z-index: 40;
      pointer-events: none;
    }
  </style>
</head>
<body>
  <div id="bar">__BAR__ · 来源：<code>__SOURCE__</code></div>
  <div id="net"></div>
  <div id="legend" aria-label="图例"></div>
  <script type="application/json" id="kg-payload">__PAYLOAD__</script>
  <script>
    const layoutMode = '__LAYOUT_MODE__';
    const payload = JSON.parse(document.getElementById('kg-payload').textContent);
    const nodes = new vis.DataSet(payload.nodes);
    const edges = new vis.DataSet(payload.edges);
    const container = document.getElementById('net');
    const data = { nodes, edges };
    const n = Math.max(1, payload.nodes.length);
    const stabIters = Math.min(720, 140 + n * 4);

    (function renderLegend() {
      const box = document.getElementById('legend');
      const leg = payload.legend || { nodes: [], edges: [] };
      let html = '<div class="leg-h">节点类型</div>';
      if (!leg.nodes || !leg.nodes.length) {
        html += '<div class="leg-row"><span class="leg-meta">（无）</span></div>';
      } else {
        leg.nodes.forEach(function (row) {
          html += '<div class="leg-row"><span class="swatch-node" style="background:' + row.color + '"></span>'
            + '<span>' + row.label + '</span>'
            + '<span class="leg-meta">×' + row.count + '</span>'
            + '<span class="leg-code">' + row.type + '</span></div>';
        });
      }
      html += '<div class="leg-h">关系（边）</div>';
      if (!leg.edges || !leg.edges.length) {
        html += '<div class="leg-row"><span class="leg-meta">（无）</span></div>';
      } else {
        leg.edges.forEach(function (row) {
          html += '<div class="leg-row"><span class="swatch-edge" style="background:' + row.color + '"></span>'
            + '<span>' + row.label + '</span>'
            + '<span class="leg-meta">×' + row.count + '</span>'
            + '<span class="leg-code">' + row.type + '</span></div>';
        });
      }
      box.innerHTML = html;
    })();

    const interaction = { hover: true, multiselect: true, navigationButtons: true };
    const edgeBase = {
      font: { align: 'middle', color: '#d4dce6', size: 10, strokeWidth: 0 },
      smooth: { type: 'continuous' }
    };

    /** 无连边的连通块分开排布（快照坐标后整体平移），避免多坨叠在一起 */
    function separateDisconnectedComponents(network, nodesDs, edgesDs) {
      var ids = nodesDs.getIds();
      if (ids.length === 0) return;
      var adj = {};
      ids.forEach(function (id) { adj[id] = []; });
      edgesDs.forEach(function (e) {
        if (adj[e.from] && adj[e.to]) {
          adj[e.from].push(e.to);
          adj[e.to].push(e.from);
        }
      });
      var visited = {};
      var comps = [];
      ids.forEach(function (start) {
        if (visited[start]) return;
        var stack = [start], comp = [];
        visited[start] = true;
        while (stack.length) {
          var u = stack.pop();
          comp.push(u);
          var nbr = adj[u] || [];
          for (var i = 0; i < nbr.length; i++) {
            var v = nbr[i];
            if (!visited[v]) { visited[v] = true; stack.push(v); }
          }
        }
        comps.push(comp);
      });
      if (comps.length <= 1) return;

      var pos = network.getPositions(ids);
      var pad = 96;
      var gap = 220;
      var boxes = [];
      for (var c = 0; c < comps.length; c++) {
        var comp = comps[c];
        var minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
        for (var i = 0; i < comp.length; i++) {
          var p = pos[comp[i]];
          if (!p) continue;
          minX = Math.min(minX, p.x);
          maxX = Math.max(maxX, p.x);
          minY = Math.min(minY, p.y);
          maxY = Math.max(maxY, p.y);
        }
        if (minX === Infinity) continue;
        var cx = (minX + maxX) / 2;
        var cy = (minY + maxY) / 2;
        var w = Math.max(maxX - minX + 2 * pad, 120);
        var h = maxY - minY + 2 * pad;
        boxes.push({ comp: comp, cx: cx, cy: cy, w: w, h: h });
      }
      boxes.sort(function (a, b) { return b.comp.length - a.comp.length; });

      var maxRowW = 2200;
      var yRow = 0;
      var bi = 0;
      while (bi < boxes.length) {
        var row = [];
        var rowW = 0;
        var rowHmax = 0;
        while (bi < boxes.length) {
          var bx = boxes[bi];
          var need = bx.w + (row.length ? gap : 0);
          if (row.length > 0 && rowW + need > maxRowW) break;
          row.push(bx);
          rowW += need;
          rowHmax = Math.max(rowHmax, bx.h);
          bi++;
        }
        var xCursor = 0;
        var midY = yRow + rowHmax / 2;
        for (var r = 0; r < row.length; r++) {
          var box = row[r];
          var targetCx = xCursor + box.w / 2;
          var dx = targetCx - box.cx;
          var dy = midY - box.cy;
          for (var j = 0; j < box.comp.length; j++) {
            var id = box.comp[j];
            var p = pos[id];
            if (p) network.moveNode(id, p.x + dx, p.y + dy);
          }
          xCursor += box.w + gap;
        }
        yRow += rowHmax + gap;
      }
    }

    let options;
    if (layoutMode === 'layered' || layoutMode === 'hierarchical') {
      options = {
        nodes: {
          shape: 'dot',
          borderWidth: 1,
          borderWidthSelected: 2,
          chosen: { node: true, label: true }
        },
        edges: Object.assign({}, edgeBase, {
          smooth: { type: 'cubicBezier', forceDirection: 'vertical', roundness: 0.06 }
        }),
        layout: {
          hierarchical: {
            direction: 'UD',
            sortMethod: 'directed',
            nodeSpacing: layoutMode === 'layered' ? 198 : 155,
            levelSeparation: layoutMode === 'layered' ? 132 : 128,
            treeSpacing: layoutMode === 'layered' ? 220 : 140,
            shakeTowards: 'roots',
            blockShifting: true,
            edgeMinimization: true
          }
        },
        physics: false,
        interaction: Object.assign({ tooltipDelay: 80 }, interaction)
      };
    } else if (layoutMode === 'live') {
      options = {
        nodes: { shape: 'dot', size: 17, font: { color: '#e8e8ec', size: 11 } },
        edges: edgeBase,
        layout: {},
        physics: {
          enabled: true,
          stabilization: { iterations: stabIters, updateInterval: 22, fit: true },
          barnesHut: {
            gravitationalConstant: -4200,
            centralGravity: 0.022,
            springLength: 165,
            springConstant: 0.028,
            damping: 0.55,
            avoidOverlap: 0.96
          }
        },
        interaction: Object.assign({ tooltipDelay: 80 }, interaction)
      };
    } else {
      options = {
        nodes: { shape: 'dot', size: 17, font: { color: '#e8e8ec', size: 11 } },
        edges: edgeBase,
        layout: {},
        physics: {
          enabled: true,
          stabilization: { iterations: stabIters, updateInterval: 22, fit: true },
          barnesHut: {
            gravitationalConstant: -3200,
            centralGravity: 0.035,
            springLength: 148,
            springConstant: 0.032,
            damping: 0.58,
            avoidOverlap: 0.95
          }
        },
        interaction: Object.assign({ tooltipDelay: 80 }, interaction)
      };
    }

    const net = new vis.Network(container, data, options);

    var postLayoutOnce = false;
    function afterLayoutSeparateAndFit() {
      if (postLayoutOnce) return;
      postLayoutOnce = true;
      net.setOptions({ physics: false });
      try {
        separateDisconnectedComponents(net, nodes, edges);
      } catch (err) {}
      try {
        net.fit({ animation: { duration: 260, easingFunction: 'easeInOutQuad' }, padding: 36 });
      } catch (e) {}
    }

    if (layoutMode === 'compact') {
      net.once('stabilizationIterationsDone', afterLayoutSeparateAndFit);
    } else if (layoutMode === 'hierarchical' || layoutMode === 'layered') {
      net.once('stabilizationIterationsDone', afterLayoutSeparateAndFit);
      setTimeout(function () {
        if (!postLayoutOnce) afterLayoutSeparateAndFit();
      }, 280);
    } else if (layoutMode === 'live') {
      net.once('stabilizationIterationsDone', function () {
        try {
          net.fit({ animation: { duration: 260, easingFunction: 'easeInOutQuad' }, padding: 36 });
        } catch (e) {}
      });
    }
  </script>
</body>
</html>
"""


def ensure_local_vis_asset(out_dir: Path) -> str:
    out_dir = out_dir.expanduser().resolve()
    target_dir = out_dir / "_static"
    target_dir.mkdir(parents=True, exist_ok=True)
    src = (_STATIC_DIR / _LOCAL_VIS_ASSET_NAME).resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    target = target_dir / _LOCAL_VIS_ASSET_NAME
    shutil.copyfile(src, target)
    return target.relative_to(out_dir).as_posix()


def write_interactive_html(
    graph_json: Path,
    out_html: Path,
    *,
    layout: str = "layered",
    max_label: int = 42,
) -> Path:
    """
    ``layout``:

    - ``layered`` (default): 各分量内严格按边方向自上而下分层，保证箭头统一朝下；布局不依赖 ``claim_main``（主论点仍可高亮边框）。
    - ``compact``: 力导向后冻结并拉开无连边子图。
    - ``hierarchical``: 同分层引擎，间距略紧（不依赖 JSON 节点顺序）。
    - ``live``: 力导向持续模拟。
    """
    if layout not in ("compact", "hierarchical", "live", "layered"):
        layout = "layered"
    graph_json = graph_json.expanduser().resolve()
    if not graph_json.is_file():
        raise FileNotFoundError(graph_json)
    nodes_raw, edges_raw = _load_normalized(graph_json)
    payload = build_vis_payload(nodes_raw, edges_raw, max_label=max_label)
    if layout == "layered" and not (payload.get("viz_meta") or {}).get("layered"):
        layout = "compact"
        logger.info("无可用分层 level，改用 compact 布局")
    if layout in ("compact", "live"):
        for n in payload.get("nodes") or []:
            if isinstance(n, dict):
                n.pop("level", None)
    inner = json.dumps(payload, ensure_ascii=False)
    inner = re.sub(r"</script", r"<\\/script", inner, flags=re.IGNORECASE)
    bar_map = {
        "layered": "分层布局：各子图严格按<strong>边方向自上而下</strong>排布，箭头统一朝下（不按 claim_main 定根）· 右下<strong>图例</strong>",
        "compact": "紧凑布局：力导向后<strong>无连边子图分行拉开</strong> · 冻结 · 右下<strong>图例</strong>",
        "hierarchical": "分层树：稳定后同样<strong>拉开互不相连子图</strong> · 右下<strong>图例</strong>",
        "live": "力导向<strong>持续模拟</strong> · 可拖拽 · 右下<strong>图例</strong>",
    }
    bar = bar_map.get(layout, bar_map["compact"])
    out_html = out_html.expanduser().resolve()
    out_html.parent.mkdir(parents=True, exist_ok=True)
    vis_src = ensure_local_vis_asset(out_html.parent)
    html = (
        _HTML_TEMPLATE.replace("__PAYLOAD__", inner)
        .replace("__SOURCE__", graph_json.name)
        .replace("__LAYOUT_MODE__", layout)
        .replace("__BAR__", bar)
        .replace("__VIS_NETWORK_SRC__", vis_src)
    )
    out_html.write_text(html, encoding="utf-8")
    logger.info("wrote %s (%d nodes, %d edges in view)", out_html, len(payload["nodes"]), len(payload["edges"]))
    return out_html


def resolve_default_graph_path(out_dir: Path) -> Path:
    out_dir = out_dir.expanduser().resolve()
    arg_path = out_dir / "argument_graph.json"
    if arg_path.is_file():
        return arg_path
    raise FileNotFoundError(f"no argument_graph.json under {out_dir}")
