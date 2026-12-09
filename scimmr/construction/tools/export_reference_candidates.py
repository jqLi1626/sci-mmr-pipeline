"""Export reference-candidate media and matching captions beside each paper input."""

from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path
from typing import Any

from scimmr.construction.shared.content_list import load_content_list
from scimmr.construction.shared.reference_candidates import (
    extract_reference_candidates,
    stitch_reference_candidate,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _paper_inputs_root() -> Path:
    return _repo_root() / "data" / "paper_inputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=_paper_inputs_root(),
        help="Root directory to scan for content_list_v2.json files.",
    )
    parser.add_argument(
        "--pattern",
        default="**/content_list_v2.json",
        help="Glob pattern relative to --root.",
    )
    parser.add_argument(
        "--output-subdir",
        default="reference_candidates_export",
        help="Per-paper output directory name created beside content_list_v2.json.",
    )
    return parser.parse_args()


def _copy_or_stitch_candidate_media(candidate: dict[str, Any], *, output_dir: Path) -> tuple[str | None, str]:
    paths = [Path(str(path)).expanduser().resolve() for path in candidate.get("source_media_paths") or [] if str(path).strip()]
    candidate_id = str(candidate.get("candidate_id") or "candidate").strip() or "candidate"
    if not paths:
        return None, "missing_source_media"
    if len(paths) == 1:
        src = paths[0]
        suffix = src.suffix or ".bin"
        dst = output_dir / f"{candidate_id}{suffix}"
        shutil.copy2(src, dst)
        return str(dst.resolve()), "copied_single"
    stitched = stitch_reference_candidate(candidate, output_dir=output_dir)
    return stitched, "stitched_multi"


def _candidate_export_row(candidate: dict[str, Any], exported_media_path: str | None, export_mode: str) -> dict[str, Any]:
    return {
        "candidate_id": str(candidate.get("candidate_id") or "").strip() or None,
        "ref_type": str(candidate.get("ref_type") or "").strip() or None,
        "citation_hint": str(candidate.get("citation_hint") or "").strip() or None,
        "caption_text": str(candidate.get("caption_text") or "").strip() or None,
        "page_index": candidate.get("page_index"),
        "source_block_index": candidate.get("source_block_index"),
        "source_pages": list(candidate.get("source_pages") or []),
        "source_media_paths": [str(path) for path in candidate.get("source_media_paths") or [] if str(path).strip()],
        "source_bboxes": candidate.get("source_bboxes") or [],
        "note": candidate.get("note"),
        "doc_order": candidate.get("doc_order"),
        "export_mode": export_mode,
        "exported_media_path": exported_media_path,
    }


def _html_text(value: Any) -> str:
    return html.escape(str(value or ""))


def _relpath(path: str | None, *, start: Path) -> str | None:
    raw = str(path or "").strip()
    if not raw:
        return None
    return str(Path(raw).resolve().relative_to(start.resolve()))


def _captions_preview_text(candidates: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for candidate in candidates:
        candidate_id = str(candidate.get("candidate_id") or "").strip() or "(none)"
        ref_type = str(candidate.get("ref_type") or "").strip() or "reference"
        citation = str(candidate.get("citation_hint") or "").strip() or "(no citation hint)"
        media_path = str(candidate.get("exported_media_path") or "").strip() or "(no media)"
        caption = str(candidate.get("caption_text") or "").strip() or "(no caption)"
        lines.append(f"[{candidate_id}] {ref_type} | {citation}")
        lines.append(f"media: {media_path}")
        lines.append(caption)
        lines.append("")
    if lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _render_gallery_html(
    *,
    title: str,
    output_dir: Path,
    content_list_path: Path,
    exported_candidates: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
) -> str:
    cards: list[str] = []
    for candidate in exported_candidates:
        candidate_id = _html_text(candidate.get("candidate_id") or "(none)")
        ref_type = _html_text(candidate.get("ref_type") or "reference")
        citation_hint = _html_text(candidate.get("citation_hint") or "(no citation hint)")
        caption_text = _html_text(candidate.get("caption_text") or "(no caption)")
        export_mode = _html_text(candidate.get("export_mode") or "")
        source_pages = ", ".join(str(page) for page in candidate.get("source_pages") or [])
        meta = [
            f"pages: {_html_text(source_pages or '-')}",
            f"mode: {export_mode}",
        ]
        note = str(candidate.get("note") or "").strip()
        if note:
            meta.append(f"note: {_html_text(note)}")
        image_rel = _relpath(candidate.get("exported_media_path"), start=output_dir)
        image_html = (
            f'<img src="{_html_text(image_rel)}" alt="{citation_hint}" loading="lazy">'
            if image_rel
            else '<div class="missing">No exported image</div>'
        )
        cards.append(
            "\n".join(
                [
                    '<article class="card">',
                    '<div class="card-head">',
                    f"<div><strong>{candidate_id}</strong> <span class=\"muted\">{ref_type}</span></div>",
                    f"<div class=\"citation\">{citation_hint}</div>",
                    "</div>",
                    f'<div class="media">{image_html}</div>',
                    f'<div class="meta">{" | ".join(meta)}</div>',
                    f'<pre class="caption">{caption_text}</pre>',
                    "</article>",
                ]
            )
        )

    warning_items = [
        "<li>"
        + _html_text(
            f"{item.get('reason')} | page={item.get('page_index')} | block={item.get('block_index')}"
        )
        + "</li>"
        for item in warnings
    ]
    warning_html = (
        "<ul class=\"warnings\">" + "".join(warning_items) + "</ul>"
        if warning_items
        else '<div class="muted">No extraction warnings.</div>'
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{_html_text(title)}</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f4f1e8;
      --panel: #fffdf8;
      --ink: #1d1b18;
      --muted: #6b645a;
      --line: #d5cec2;
      --accent: #8f3b2e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font: 15px/1.45 Georgia, "Times New Roman", serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, #fff7e3 0, transparent 28%),
        linear-gradient(180deg, #f2eee5 0%, var(--bg) 100%);
    }}
    .page {{
      max-width: 1480px;
      margin: 0 auto;
      padding: 28px 24px 40px;
    }}
    .hero {{
      margin-bottom: 18px;
      padding: 18px 20px;
      border: 1px solid var(--line);
      border-radius: 18px;
      background: rgba(255, 253, 248, 0.92);
      backdrop-filter: blur(6px);
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 28px;
      line-height: 1.1;
    }}
    .muted {{
      color: var(--muted);
    }}
    .stats {{
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      margin-top: 12px;
    }}
    .stat {{
      padding: 8px 12px;
      border: 1px solid var(--line);
      border-radius: 999px;
      background: #fff;
    }}
    .layout {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) 320px;
      gap: 18px;
      align-items: start;
    }}
    .gallery {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 16px;
    }}
    .card, .sidebox {{
      border: 1px solid var(--line);
      border-radius: 18px;
      background: var(--panel);
      overflow: hidden;
      box-shadow: 0 12px 24px rgba(29, 27, 24, 0.06);
    }}
    .card-head {{
      padding: 14px 16px 10px;
      border-bottom: 1px solid var(--line);
      background: linear-gradient(180deg, #fff8eb 0%, #fffdf8 100%);
    }}
    .citation {{
      margin-top: 4px;
      color: var(--accent);
      font-weight: 700;
    }}
    .media {{
      min-height: 240px;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 12px;
      background:
        linear-gradient(135deg, rgba(143, 59, 46, 0.05), rgba(214, 173, 96, 0.08)),
        #fff;
    }}
    img {{
      display: block;
      width: 100%;
      max-height: 540px;
      object-fit: contain;
      border-radius: 10px;
      background: white;
    }}
    .meta {{
      padding: 10px 16px 0;
      font-size: 13px;
      color: var(--muted);
    }}
    .caption {{
      margin: 0;
      padding: 12px 16px 16px;
      white-space: pre-wrap;
      word-break: break-word;
      font: 13px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
      background: transparent;
    }}
    .sidebox {{
      padding: 16px;
      position: sticky;
      top: 18px;
    }}
    .sidebox h2 {{
      margin: 0 0 12px;
      font-size: 18px;
    }}
    .warnings {{
      margin: 0;
      padding-left: 18px;
    }}
    .warnings li + li {{
      margin-top: 8px;
    }}
    .missing {{
      color: var(--muted);
      font-style: italic;
    }}
    @media (max-width: 1100px) {{
      .layout {{
        grid-template-columns: 1fr;
      }}
      .sidebox {{
        position: static;
      }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <section class="hero">
      <h1>{_html_text(title)}</h1>
      <div class="muted">{_html_text(content_list_path.parent.name)}</div>
      <div class="stats">
        <div class="stat">Candidates: {len(exported_candidates)}</div>
        <div class="stat">Warnings: {len(warnings)}</div>
        <div class="stat">Source: {_html_text(content_list_path.name)}</div>
      </div>
    </section>
    <section class="layout">
      <section class="gallery">
        {''.join(cards) if cards else '<div class="sidebox">No candidates extracted.</div>'}
      </section>
      <aside class="sidebox">
        <h2>Warnings</h2>
        {warning_html}
      </aside>
    </section>
  </main>
</body>
</html>
"""


def _render_batch_index_html(*, root: Path, summaries: list[dict[str, Any]], output_subdir: str) -> str:
    rows: list[str] = []
    for summary in summaries:
        output_dir = Path(str(summary.get("output_dir") or "")).resolve()
        gallery_path = output_dir / "reference_candidates_gallery.html"
        rel_gallery = gallery_path.relative_to(root)
        rel_paper = output_dir.parent.relative_to(root)
        rows.append(
            "<tr>"
            f"<td><a href=\"{_html_text(str(rel_gallery))}\">{_html_text(str(rel_paper))}</a></td>"
            f"<td>{int(summary.get('candidate_count') or 0)}</td>"
            f"<td>{int(summary.get('warning_count') or 0)}</td>"
            "</tr>"
        )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Reference Candidate Galleries</title>
  <style>
    body {{
      margin: 0;
      font: 15px/1.45 Georgia, "Times New Roman", serif;
      color: #1d1b18;
      background: #f4f1e8;
    }}
    main {{
      max-width: 1080px;
      margin: 0 auto;
      padding: 28px 24px 40px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: #fffdf8;
      border: 1px solid #d5cec2;
      border-radius: 16px;
      overflow: hidden;
    }}
    th, td {{
      padding: 12px 14px;
      border-bottom: 1px solid #e4ddd2;
      text-align: left;
    }}
    th {{
      background: #fff8eb;
    }}
    a {{
      color: #8f3b2e;
      text-decoration: none;
    }}
  </style>
</head>
<body>
  <main>
    <h1>Reference Candidate Galleries</h1>
    <p>Each row links to a per-paper gallery generated from the real reference-candidate extraction step.</p>
    <table>
      <thead>
        <tr><th>Paper</th><th>Candidates</th><th>Warnings</th></tr>
      </thead>
      <tbody>
        {''.join(rows)}
      </tbody>
    </table>
  </main>
</body>
</html>
"""


def export_one(content_list_path: Path, *, output_subdir: str) -> dict[str, Any]:
    content_list_path = content_list_path.expanduser().resolve()
    pages = load_content_list(content_list_path)
    source_root = content_list_path.parent
    candidates, warnings = extract_reference_candidates(pages, source_root=source_root)

    out_dir = source_root / output_subdir
    media_dir = out_dir / "media"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    media_dir.mkdir(parents=True, exist_ok=True)

    exported_candidates: list[dict[str, Any]] = []
    for candidate in candidates:
        patch = dict(candidate)
        exported_media_path, export_mode = _copy_or_stitch_candidate_media(patch, output_dir=media_dir)
        exported_candidates.append(_candidate_export_row(patch, exported_media_path, export_mode))

    (out_dir / "reference_candidates.json").write_text(
        json.dumps(exported_candidates, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "candidate_warnings.json").write_text(
        json.dumps(warnings, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "captions_for_matching.txt").write_text(
        _captions_preview_text(exported_candidates),
        encoding="utf-8",
    )
    gallery_path = out_dir / "reference_candidates_gallery.html"
    gallery_path.write_text(
        _render_gallery_html(
            title=f"Reference Candidates: {content_list_path.parent.name}",
            output_dir=out_dir,
            content_list_path=content_list_path,
            exported_candidates=exported_candidates,
            warnings=warnings,
        ),
        encoding="utf-8",
    )
    summary = {
        "content_list_path": str(content_list_path),
        "output_dir": str(out_dir),
        "candidate_count": len(exported_candidates),
        "warning_count": len(warnings),
        "gallery_path": str(gallery_path),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> int:
    args = parse_args()
    root = args.root.expanduser().resolve()
    files = sorted(root.glob(args.pattern))
    if not files:
        raise SystemExit(f"no files matched {args.pattern!r} under {root}")

    summaries: list[dict[str, Any]] = []
    for content_list_path in files:
        summary = export_one(content_list_path, output_subdir=str(args.output_subdir))
        summaries.append(summary)
        print(
            f"[exported] {content_list_path.parent} | candidates={summary['candidate_count']} | warnings={summary['warning_count']}"
        )

    report = {
        "root": str(root),
        "output_subdir": str(args.output_subdir),
        "papers": summaries,
    }
    report_path = root / f"{args.output_subdir}_batch_summary.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    index_path = root / f"{args.output_subdir}_batch_summary.html"
    index_path.write_text(
        _render_batch_index_html(root=root, summaries=summaries, output_subdir=str(args.output_subdir)),
        encoding="utf-8",
    )
    print(f"[summary] {report_path}")
    print(f"[index] {index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
