"""Audit MinerU ``content_list_v2.json`` block types for graph-building inputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

CURRENT_USAGE = {
    "title": "body_text",
    "paragraph": "body_text",
    "image": "reference_inventory",
    "table": "reference_inventory",
    "page_header": "skipped_boilerplate",
    "page_number": "skipped_boilerplate",
    "page_aside_text": "skipped_boilerplate",
}

RECOMMENDATION = {
    "title": ("keep_core", "section headings help the LLM preserve discourse structure."),
    "paragraph": ("keep_core", "main claims, evidence statements, and method descriptions live here."),
    "image": ("keep_core", "figure caption/footnote and image path define proof references."),
    "table": ("keep_core", "table caption/footnote and table path define proof references."),
    "list": ("keep_optional", "bullet-point findings or contributions can contain usable claims."),
    "equation_interline": ("conditional", "keep only for formula-heavy papers where equations carry claim semantics."),
    "algorithm": ("usually_drop", "algorithm blocks are mostly method procedure, not figure-grounded evidence."),
    "code": ("usually_drop", "code snippets rarely contribute stable argument nodes for this KG."),
    "page_header": ("drop_noise", "running headers are boilerplate."),
    "page_number": ("drop_noise", "page numbers are boilerplate."),
    "page_aside_text": ("drop_noise", "margin text is usually arXiv metadata or side notes."),
    "page_footer": ("drop_noise", "footers are usually venue/date metadata."),
    "page_footnote": ("drop_noise", "author affiliations and correspondence seldom help graph extraction."),
}


def _title_text(content: dict[str, Any]) -> str:
    return "".join(
        str(part.get("content") or "")
        for part in content.get("title_content") or []
        if isinstance(part, dict)
    ).strip()


def _subtype_pairs(block: dict[str, Any]) -> list[tuple[str, str]]:
    block_type = str(block.get("type") or "<missing>")
    content = block.get("content")
    if not isinstance(content, dict):
        return []

    pairs: list[tuple[str, str]] = []
    if block_type == "list":
        list_type = str(content.get("list_type") or "<missing>")
        pairs.append(("list_type", list_type))
    elif block_type == "table":
        pairs.append(("table_type", str(content.get("table_type") or "<missing>")))
        pairs.append(("table_nest_level", str(content.get("table_nest_level") or "<missing>")))
        pairs.append(("has_caption", "yes" if content.get("table_caption") else "no"))
        pairs.append(("has_footnote", "yes" if content.get("table_footnote") else "no"))
    elif block_type == "image":
        pairs.append(("has_caption", "yes" if content.get("image_caption") else "no"))
        pairs.append(("has_footnote", "yes" if content.get("image_footnote") else "no"))
    elif block_type == "equation_interline":
        pairs.append(("math_type", str(content.get("math_type") or "<missing>")))
    elif block_type == "code":
        pairs.append(("code_language", str(content.get("code_language") or "<missing>")))
        pairs.append(("has_caption", "yes" if content.get("code_caption") else "no"))
    elif block_type == "algorithm":
        pairs.append(("has_caption", "yes" if content.get("algorithm_caption") else "no"))
    elif block_type == "title":
        pairs.append(("level", str(content.get("level") or "<missing>")))
        title_text = _title_text(content).lower()
        if title_text in {"references", "bibliography"}:
            pairs.append(("title_role", "reference_boundary"))
        elif title_text.startswith("acknowledg"):
            pairs.append(("title_role", "ack_boundary"))
        else:
            pairs.append(("title_role", "content_heading"))
    return pairs


def subtype_recommendation(block_type: str, subtype_name: str, subtype_value: str) -> tuple[str, str]:
    if block_type == "list" and subtype_name == "list_type":
        if subtype_value == "text_list":
            return "keep_optional", "bulleted findings, contributions, or settings can add useful claim text."
        if subtype_value == "reference_list":
            return "drop_noise", "bibliographic entries should not enter graph extraction."
    if block_type == "title" and subtype_name == "title_role":
        if subtype_value == "reference_boundary":
            return "keep_as_cutoff_signal", "use it to stop正文拼接, but do not feed the references themselves."
        if subtype_value == "ack_boundary":
            return "drop_after_boundary", "acknowledgements usually mark the end of useful argument text."
    if block_type == "image" and subtype_name == "has_caption":
        if subtype_value == "yes":
            return "keep_core", "captioned images can be aligned to Figure labels."
        return "keep_with_grouping_only", "uncaptioned image crops are useful only when grouped under a later total caption."
    if block_type == "table" and subtype_name == "table_type":
        return "keep_core", "both simple and complex tables can serve as proof references."
    if block_type == "equation_interline" and subtype_name == "math_type":
        return "conditional", "formula blocks are only worth feeding when equations are central to the claim semantics."
    if block_type == "code" and subtype_name == "code_language":
        return "usually_drop", "language does not change the fact that code blocks are usually not graph evidence here."
    return "follow_parent_type", "inherit the parent block-type policy."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/paper_inputs"),
        help="Root directory to scan for content_list_v2.json files.",
    )
    parser.add_argument(
        "--pattern",
        default="**/content_list_v2.json",
        help="Glob pattern relative to --root.",
    )
    return parser.parse_args()


def load_pages(path: Path) -> list[list[dict[str, Any]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"expected top-level list in {path}")
    pages: list[list[dict[str, Any]]] = []
    for page in raw:
        if isinstance(page, list):
            pages.append([block for block in page if isinstance(block, dict)])
        elif isinstance(page, dict):
            pages.append([page])
    return pages


def summarize_file(path: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    for page in load_pages(path):
        for block in page:
            block_type = str(block.get("type") or "<missing>")
            counts[block_type] += 1
    return counts


def recommendation_for(block_type: str) -> tuple[str, str]:
    return RECOMMENDATION.get(block_type, ("review_manually", "unknown type; inspect a sample before changing input policy."))


def current_usage_for(block_type: str) -> str:
    return CURRENT_USAGE.get(block_type, "ignored_today")


def format_counts(counts: Counter[str]) -> list[str]:
    lines: list[str] = []
    for block_type, total in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        usage = current_usage_for(block_type)
        rec, reason = recommendation_for(block_type)
        lines.append(f"- {block_type}: total={total}, current={usage}, recommendation={rec}")
        lines.append(f"  rationale: {reason}")
    return lines


def format_per_file(per_file: dict[Path, Counter[str]], root: Path) -> list[str]:
    lines: list[str] = []
    for path in sorted(per_file):
        rel = path.relative_to(root)
        counts = per_file[path]
        parts = [f"{block_type}={counts[block_type]}" for block_type in sorted(counts)]
        lines.append(f"- {rel}")
        lines.append(f"  types: {', '.join(parts)}")
    return lines


def format_subtypes(subtypes: dict[tuple[str, str], Counter[str]]) -> list[str]:
    lines: list[str] = []
    for (block_type, subtype_name) in sorted(subtypes):
        lines.append(f"### {block_type} :: {subtype_name}")
        for subtype_value, total in sorted(subtypes[(block_type, subtype_name)].items(), key=lambda item: (-item[1], item[0])):
            rec, reason = subtype_recommendation(block_type, subtype_name, subtype_value)
            lines.append(f"- {subtype_value}: total={total}, recommendation={rec}")
            lines.append(f"  rationale: {reason}")
        lines.append("")
    if lines and not lines[-1]:
        lines.pop()
    return lines


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    files = sorted(root.glob(args.pattern))
    if not files:
        raise SystemExit(f"no files matched {args.pattern!r} under {root}")

    aggregate: Counter[str] = Counter()
    subtype_counts: dict[tuple[str, str], Counter[str]] = {}
    per_file: dict[Path, Counter[str]] = {}
    for path in files:
        counts = summarize_file(path)
        per_file[path] = counts
        aggregate.update(counts)
        for page in load_pages(path):
            for block in page:
                block_type = str(block.get("type") or "<missing>")
                for subtype_name, subtype_value in _subtype_pairs(block):
                    key = (block_type, subtype_name)
                    subtype_counts.setdefault(key, Counter())[subtype_value] += 1

    print("# content_list_v2.json type audit")
    print()
    print(f"scanned_files: {len(files)}")
    print(f"distinct_types: {len(aggregate)}")
    print()
    print("## aggregate")
    for line in format_counts(aggregate):
        print(line)
    print()
    print("## current extractor boundary")
    print("- body_text today only uses: title, paragraph")
    print("- reference inventory today only uses: image, table")
    print("- default content_list fallback explicitly skips: page_header, page_number, page_aside_text")
    print("- everything else currently present in MinerU output is ignored unless you extend shared/content_list.py")
    print()
    print("## recommended graph-stage policy")
    print("- keep_core: title, paragraph, image, table")
    print("- keep_optional: list.text_list")
    print("- drop_noise: list.reference_list")
    print("- conditional: equation_interline")
    print("- usually_drop: algorithm, code")
    print("- drop_noise: page_header, page_number, page_aside_text, page_footer, page_footnote")
    print()
    print("## subtype breakdown")
    for line in format_subtypes(subtype_counts):
        print(line)
    print()
    print("## per file")
    for line in format_per_file(per_file, root):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
