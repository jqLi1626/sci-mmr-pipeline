#!/usr/bin/env python3
"""Render argument_graph.json files to argument-unit visualization HTML pages."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def _paper_inputs_root() -> Path:
    return Path(__file__).resolve().parents[4] / "data" / "paper_inputs"


def _images_dir_near(path: Path | None) -> Path | None:
    if path is None:
        return None
    candidate = path.expanduser().resolve()
    base = candidate if candidate.is_dir() else candidate.parent
    images_dir = base / "images"
    if images_dir.is_dir():
        return images_dir
    return None


def _resolve_declared_path(raw_path: str, *, base_path: Path) -> Path:
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    base_dir = base_path.expanduser()
    if not base_dir.is_dir():
        base_dir = base_dir.parent
    return (base_dir / candidate).resolve()


def infer_images_dir(data: dict[str, Any], json_path: Path) -> Path | None:
    """Resolve figure/table preview images under the current paper_inputs layout."""
    content_list_path = str(data.get("content_list_path") or "").strip()
    if content_list_path:
        nearby = _images_dir_near(_resolve_declared_path(content_list_path, base_path=json_path))
        if nearby is not None:
            return nearby

    nearby = _images_dir_near(json_path)
    if nearby is not None:
        return nearby

    paper_id = str(data.get("article_id") or "").strip()
    if not paper_id:
        return None

    root = _paper_inputs_root()
    if not root.is_dir():
        return None

    patterns = [
        f"**/{paper_id}/images",
        f"**/{paper_id}/vlm/images",
        f"**/{paper_id}_parsed/images",
    ]
    for pattern in patterns:
        matches = sorted(root.glob(pattern))
        for candidate in matches:
            if candidate.is_dir():
                return candidate
    return None


def relpath_or_abs(target: Path, base: Path) -> str:
    """Prefer relative path from base to target, fall back to absolute."""
    try:
        rel = os.path.relpath(target.resolve(), start=base.resolve())
        return rel.replace("\\", "/")
    except Exception:
        return str(target.resolve()).replace("\\", "/")


def build_html(data: dict[str, Any], images_base: str) -> str:
    edges = data.get("edges", []) or []
    nodes = data.get("nodes", []) or []
    non_ref_nodes = [
        n for n in nodes if n.get("type") not in {"figure_ref", "table_ref"}
    ]
    article_id = str(data.get("article_id") or "")
    summary = str(data.get("article_summary") or "")
    data_json = json.dumps(data, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>论证图 · 论证单元列表 · {article_id}</title>
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{ margin: 0; width: 100%; max-width: 100%; overflow-x: hidden; }}
    body {{ font-family: "Segoe UI", system-ui, sans-serif; background: #0c0e12; color: #e4e7ee; line-height: 1.5; }}
    header {{ padding: 20px 24px; background: linear-gradient(155deg, #151922 0%, #0d0f14 100%); border-bottom: 1px solid #2a3142; }}
    header h1 {{ margin: 0 0 6px; font-size: 1.35rem; font-weight: 600; }}
    header .summary {{ font-size: 14px; color: #8b94a8; max-width: 920px; margin-top: 8px; }}
    .toolbar {{ display: flex; flex-wrap: wrap; gap: 12px 20px; align-items: center; padding: 14px 24px; background: #12151c; border-bottom: 1px solid #252a36; }}
    .toolbar label {{ font-size: 13px; color: #9aa3b8; display: flex; align-items: center; gap: 8px; }}
    select, input[type="search"] {{ background: #1a1f2a; border: 1px solid #353b4d; color: #e8ebf2; padding: 8px 12px; border-radius: 8px; font-size: 13px; }}
    main {{
      max-width: 1100px;
      margin: 0 auto;
      padding: 20px 24px 48px;
      width: 100%;
    }}
    main h2 {{ margin: 0 0 16px; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.08em; color: #6b7588; }}
    .panel-card {{ background: #161b24; border: 1px solid #2a3140; border-radius: 10px; margin-bottom: 14px; overflow: hidden; }}
    .panel-card[data-ref="1"] {{ border-color: #3d6a8f; box-shadow: 0 0 0 1px rgba(61,106,143,0.25); }}
    .panel-head {{ padding: 10px 14px; background: #1a202c; border-bottom: 1px solid #2a3140; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
    .panel-meta {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
    .badge {{ font-size: 11px; font-weight: 700; padding: 3px 10px; border-radius: 4px; }}
    .t-target {{ background: #263248; color: #bed1ff; }}
    .t-proven {{ background: #4a2540; color: #f5b8dd; }}
    .t-supp {{ background: #1a3d4a; color: #8ee9ff; }}
    .panel-ids {{ font-size: 11px; color: #7a8499; font-family: ui-monospace, monospace; }}
    .panel-body {{ padding: 14px; }}
    .target-wrap {{ margin-bottom: 16px; }}
    .target-wrap:last-child {{ margin-bottom: 0; }}
    .group-block {{ margin-top: 16px; padding-top: 14px; border-top: 1px solid #252c3b; }}
    .group-title {{ display: flex; align-items: center; gap: 8px; margin: 0 0 10px; font-size: 12px; letter-spacing: 0.04em; text-transform: uppercase; color: #8f9ab2; }}
    .incoming-list {{ display: grid; gap: 12px; }}
    .incoming-item {{ padding: 12px; border: 1px solid #2b3344; border-radius: 10px; background: #111722; }}
    .incoming-meta {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }}
    .rationale {{ margin-bottom: 10px; padding: 10px 12px; border: 1px solid #2e3444; border-radius: 8px; background: #121722; }}
    .rationale .k {{ display: inline-block; margin-right: 6px; font-size: 10px; letter-spacing: 0.06em; text-transform: uppercase; color: #7f8aa3; }}
    .rationale .v {{ font-size: 13px; color: #ced6e7; }}
    .node-block {{ margin-bottom: 0; }}
    .nb-type {{ font-size: 10px; text-transform: uppercase; letter-spacing: 0.06em; color: #6b7588; margin-bottom: 4px; }}
    .nb-label {{ font-size: 14px; color: #dce0ea; }}
    .ref-media {{ margin-top: 10px; border-radius: 8px; overflow: hidden; border: 1px solid #333a4d; background: #080a0e; }}
    .ref-media img {{ display: block; width: 100%; height: auto; max-height: 320px; object-fit: contain; cursor: zoom-in; }}
    .ref-caption {{ font-size: 12px; color: #8b94a8; padding: 8px 10px; background: #12151c; }}
    .node-role {{ margin-bottom: 8px; font-size: 11px; color: #93a0ba; letter-spacing: 0.04em; text-transform: uppercase; }}
    .empty-state {{ padding: 14px; border: 1px dashed #334056; border-radius: 10px; color: #8b94a8; background: #10151e; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 10px 16px; font-size: 12px; color: #7a8499; padding: 0 24px 12px; }}
    .lg {{ display: inline-flex; align-items: center; gap: 6px; }}
    .dot {{ width: 11px; height: 11px; border-radius: 3px; }}
    #lightbox {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.88); z-index: 9999; align-items: center; justify-content: center; padding: 24px; }}
    #lightbox.show {{ display: flex; }}
    #lightbox img {{ max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 4px; }}
    #lightbox .close {{ position: absolute; top: 16px; right: 20px; color: #fff; font-size: 28px; cursor: pointer; opacity: 0.8; }}
  </style>
</head>
<body>
  <header>
    <h1>论证图（Argument Graph）论证单元列表</h1>
    <p class="summary" id="article-summary">{summary}</p>
  </header>
  <div class="toolbar">
    <label>边类型 <select id="f-type"><option value="">全部</option><option value="proven_by">proven_by</option><option value="supported_by">supported_by</option></select></label>
    <label><input type="checkbox" id="f-refonly"/> 仅显示包含图/表引用来源的单元</label>
    <label>搜索 <input type="search" id="f-q" placeholder="目标节点或支撑节点关键词"/></label>
  </div>
  <div class="legend" id="legend"></div>
  <main>
    <h2 id="panel-section-title">全部论证单元（{len(non_ref_nodes)} 个）</h2>
    <div id="panel-list"></div>
  </main>
  <div id="lightbox" aria-hidden="true"><span class="close" id="lb-close">&times;</span><img id="lb-img" alt=""/></div>
  <script type="application/json" id="graph-raw">{data_json}</script>
  <script>
  (function() {{
    const IMAGES_BASE = {json.dumps(images_base)};
    const G = JSON.parse(document.getElementById("graph-raw").textContent);
    const nodeById = Object.fromEntries((G.nodes || []).map(n => [n.id, n]));

    function esc(s) {{
      return String(s || "").replace(/</g, "&lt;");
    }}
    function isRefNode(n) {{
      return n && (n.type === "figure_ref" || n.type === "table_ref");
    }}
    function nodeMediaHtml(n, side) {{
      if (!n) return "";
      let files = [];
      let cap = "";
      const citation = ((n.attributes && n.attributes.citation) || n.citation_hint || "").trim();
      if (n.type === "figure_ref") {{
        files = n.media_path ? [n.media_path] : [];
        cap = (citation || "Figure") + " — " + (n.caption_text || n.label || "").slice(0, 120);
      }} else if (n.type === "table_ref") {{
        files = n.media_path ? [n.media_path] : [];
        cap = (citation || "Table") + " — " + (n.caption_text || n.label || "").slice(0, 120);
      }}
      if (!files.length) return "";
      return files.map(function(file, idx) {{
        const url = String(file || "").startsWith("/") ? String(file) : IMAGES_BASE + file;
        const itemCap = files.length === 1 ? cap : cap + " [" + (idx + 1) + "]";
        return (
          '<div class="ref-media" data-side="' + side + '">' +
          '<img src="' + url + '" alt="" loading="lazy" data-full="' + url.replace(/"/g, "&quot;") + '"/>' +
          '<div class="ref-caption">' + esc(itemCap) + "</div></div>"
        );
      }}).join('');
    }}

    document.getElementById("article-summary").textContent = G.article_summary || "";
    document.getElementById("panel-section-title").textContent = "全部论证单元（" + ((G.nodes || []).filter(n => !isRefNode(n)).length) + " 个）";

    const typeColors = {{
      claim: "#5b7fd4",
      evidence: "#3d9b6e",
      figure_ref: "#c9782e",
      table_ref: "#9b5cc9",
      established_basis: "#6b7280"
    }};
    const legendEl = document.getElementById("legend");
    legendEl.innerHTML = Object.entries(typeColors).map(([t, c]) =>
      '<span class="lg"><span class="dot" style="background:' + c + '"></span>' + t + "</span>"
    ).join("");

    const panels = (G.nodes || [])
      .filter(n => !isRefNode(n))
      .map((target, idx) => {{
        const incoming = (G.edges || [])
          .map((edge, edgeIdx) => Object.assign({{ __edgeIdx: edgeIdx }}, edge))
          .flatMap(edge => {{
            if (edge.type === "supported_by" && edge.source === target.id) {{
              return [Object.assign({{}}, edge, {{
                __peerId: edge.target,
                __peerRole: "支持该点的来源"
              }})];
            }}
            if (edge.type === "proven_by" && target.type === "evidence" && edge.source === target.id) {{
              return [Object.assign({{}}, edge, {{
                __peerId: edge.target,
                __peerRole: "证明该点的来源"
              }})];
            }}
            if (edge.type === "proven_by" && target.type === "established_basis" && edge.target === target.id) {{
              return [Object.assign({{}}, edge, {{
                __peerId: edge.source,
                __peerRole: "证明该点的来源"
              }})];
            }}
            return [];
          }});
        return {{
          idx,
          target,
          incoming
        }};
      }});

    const listEl = document.getElementById("panel-list");

    function block(n, role) {{
      if (!n) return "";
      const media = nodeMediaHtml(n, role || "");
      return (
        '<div class="node-block">' +
        (role ? '<div class="node-role">' + esc(role) + "</div>" : "") +
        '<div class="nb-type">' + esc(n.type) + "</div>" +
        '<div class="nb-label"><strong>' + esc(n.id) + '</strong><br/>' + esc(n.label) + '</div>' +
        media +
        "</div>"
      );
    }}

    function renderIncomingItem(e) {{
      const peer = nodeById[e.__peerId];
      return (
        '<div class="incoming-item">' +
          '<div class="incoming-meta">' +
            '<span class="badge ' + (e.type === "proven_by" ? "t-proven" : "t-supp") + '">' + esc(e.type) + "</span>" +
            '<span class="panel-ids">' + esc(e.source) + " → " + esc(e.target) + "</span>" +
          "</div>" +
          (e.rationale
            ? '<div class="rationale"><span class="k">Rationale</span><span class="v">' + esc(e.rationale) + "</span></div>"
            : "") +
          block(peer, e.__peerRole || "相关节点") +
        "</div>"
      );
    }}

    function renderPanelCard(panel) {{
      const hasRef = panel.incoming.some(e => isRefNode(nodeById[e.__peerId]));
      const card = document.createElement("div");
      card.className = "panel-card";
      card.dataset.panelId = "p" + panel.idx;
      if (hasRef) card.dataset.ref = "1";

      const proven = panel.incoming.filter(e => e.type === "proven_by");
      const supported = panel.incoming.filter(e => e.type === "supported_by");
      const total = panel.incoming.length;

      card.innerHTML =
        '<div class="panel-head">' +
          '<div class="panel-meta">' +
            '<span class="badge t-target">' + esc(panel.target.type) + "</span>" +
            '<span class="panel-ids">' + esc(panel.target.id) + "</span>" +
          "</div>" +
          '<div class="panel-ids">incoming: ' + total + ' · proven_by: ' + proven.length + ' · supported_by: ' + supported.length + "</div>" +
        "</div>";

      const body = document.createElement("div");
      body.className = "panel-body";
      body.innerHTML = '<div class="target-wrap">' + block(panel.target, "当前非 ref 点") + "</div>";

      if (!total) {{
        const empty = document.createElement("div");
        empty.className = "empty-state";
        empty.textContent = "这个点当前没有被其他点支持或证明。";
        body.appendChild(empty);
      }}

      [
        ["proven_by", "被证明来源", proven, "t-proven"],
        ["supported_by", "被支持来源", supported, "t-supp"],
      ].forEach(([kind, title, items, badgeClass]) => {{
        if (!items.length) return;
        const section = document.createElement("section");
        section.className = "group-block";
        section.dataset.edgeType = kind;
        section.innerHTML =
          '<div class="group-title">' +
            '<span class="badge ' + badgeClass + '">' + esc(kind) + "</span>" +
            '<span>' + esc(title) + "（" + items.length + "）</span>" +
          "</div>" +
          '<div class="incoming-list">' + items.map(renderIncomingItem).join("") + "</div>";
        body.appendChild(section);
      }});

      card.appendChild(body);
      return card;
    }}

    function applyFilters() {{
      const ft = document.getElementById("f-type").value;
      const refOnly = document.getElementById("f-refonly").checked;
      const q = (document.getElementById("f-q").value || "").trim().toLowerCase();
      const filteredPanels = panels.map(panel => {{
        let incoming = panel.incoming.slice();
        if (ft) {{
          incoming = incoming.filter(e => e.type === ft);
        }}
        if (refOnly) {{
          incoming = incoming.filter(e => isRefNode(nodeById[e.__peerId]));
        }}
        if (q) {{
          incoming = incoming.filter(e => {{
            const peer = nodeById[e.__peerId];
            const hay = (
              e.source + " " +
              e.target + " " +
              (e.rationale || "") + " " +
              ((peer && peer.id) || "") + " " +
              ((peer && peer.type) || "") + " " +
              ((peer && peer.label) || "")
            ).toLowerCase();
            return hay.includes(q);
          }});
        }}
        return {{
          idx: panel.idx,
          target: panel.target,
          incoming
        }};
      }}).filter(panel => {{
        if (!ft && !refOnly && !q) return true;
        if (panel.incoming.length > 0) return true;
        if (q && !ft && !refOnly) {{
          const targetHay = (
            panel.target.id + " " + (panel.target.label || "") + " " + (panel.target.type || "")
          ).toLowerCase();
          return targetHay.includes(q);
        }}
        return false;
      }});

      listEl.innerHTML = "";
      filteredPanels.forEach(panel => {{
        const card = renderPanelCard(panel);
        listEl.appendChild(card);
      }});
      document.getElementById("panel-section-title").textContent = "全部论证单元（" + filteredPanels.length + " 个）";
    }}

    document.getElementById("f-type").addEventListener("change", applyFilters);
    document.getElementById("f-refonly").addEventListener("change", applyFilters);
    document.getElementById("f-q").addEventListener("input", applyFilters);

    const lb = document.getElementById("lightbox");
    const lbImg = document.getElementById("lb-img");
    document.getElementById("lb-close").onclick = () => {{ lb.classList.remove("show"); }};
    lb.onclick = (ev) => {{ if (ev.target === lb) lb.classList.remove("show"); }};
    listEl.addEventListener("click", function(ev) {{
      const img = ev.target.closest("img[data-full]");
      if (!img) return;
      ev.preventDefault();
      lbImg.src = img.getAttribute("data-full");
      lb.classList.add("show");
    }});

    applyFilters();
  }})();
  </script>
</body>
</html>
"""


def collect_json_files(inputs: list[str], pattern: str, recursive: bool) -> list[Path]:
    files: set[Path] = set()
    for raw in inputs:
        p = Path(raw).expanduser().resolve()
        if p.is_file():
            files.add(p)
            continue
        if p.is_dir():
            glob_pat = f"**/{pattern}" if recursive else pattern
            for candidate in p.glob(glob_pat):
                if candidate.is_file():
                    files.add(candidate.resolve())
            continue
    return sorted(files)


def render_one(
    json_path: Path,
    output_name: str,
    output_override: Path | None,
    images_dir_override: Path | None,
) -> tuple[Path, str]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    out_path = output_override if output_override else (json_path.parent / output_name)

    images_dir = images_dir_override or infer_images_dir(data, json_path)
    if images_dir:
        images_base = relpath_or_abs(images_dir, out_path.parent)
        if not images_base.endswith("/"):
            images_base += "/"
    else:
        images_base = "./"

    html = build_html(data, images_base=images_base)
    out_path.write_text(html, encoding="utf-8")
    return out_path, images_base


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render argument_graph.json files to argument-unit visualization HTML."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="argument_graph.json path(s) or directory path(s)",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output HTML path. Only valid when exactly one JSON file is rendered.",
    )
    parser.add_argument(
        "--output-name",
        default="argument_graph_edges_viz.html",
        help="Per-json output filename when --output is not provided (default: argument_graph_viz.html)",
    )
    parser.add_argument(
        "--images-dir",
        help="Override images dir (figure/table jpgs). Applied to all rendered files.",
    )
    parser.add_argument(
        "--pattern",
        default="argument_graph.json",
        help="Filename pattern to search in directory inputs (default: argument_graph.json)",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Recursively search directory inputs for JSON files.",
    )
    args = parser.parse_args()

    json_files = collect_json_files(args.inputs, pattern=args.pattern, recursive=args.recursive)
    if not json_files:
        raise SystemExit("[err] No JSON files found. Check input paths/pattern.")

    output_override = Path(args.output).expanduser().resolve() if args.output else None
    if output_override and len(json_files) != 1:
        raise SystemExit("[err] --output can only be used when rendering exactly one JSON file.")

    images_dir_override = Path(args.images_dir).expanduser().resolve() if args.images_dir else None

    print(f"[info] Found {len(json_files)} JSON file(s).")
    for json_path in json_files:
        out_path, images_base = render_one(
            json_path=json_path,
            output_name=args.output_name,
            output_override=output_override,
            images_dir_override=images_dir_override,
        )
        print(f"[ok] json: {json_path}")
        print(f"[ok] html: {out_path}")
        print(f"[ok] images_base: {images_base}")


if __name__ == "__main__":
    main()
