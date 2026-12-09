"""Stage an exact benchmark view containing QA JSON files for caption-only runs."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scimmr.construction.shared.article_dir_names import extract_article_id_from_dirname


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data


def _sample_key(discipline: str, article: str, candidate_id: str) -> str:
    return f"{discipline}::{article}::{candidate_id}"


def _payload_key(payload: dict[str, Any], *, discipline: str, candidate_id: str) -> str:
    article = str(payload.get("article_id") or "").strip()
    payload_candidate = str(payload.get("candidate_id") or candidate_id).strip()
    if not article or not payload_candidate:
        raise ValueError("QA payload is missing article_id or candidate_id")
    return _sample_key(discipline, article, payload_candidate)


def _validate_captions(payload: dict[str, Any], *, key: str) -> tuple[int, list[str]]:
    subgraph = payload.get("subgraph")
    nodes = subgraph.get("nodes") if isinstance(subgraph, dict) else None
    reference_nodes = {
        str(node.get("id") or "").strip(): node
        for node in nodes or []
        if isinstance(node, dict)
        and str(node.get("type") or "").strip().lower() in {"figure_ref", "table_ref"}
        and str(node.get("id") or "").strip()
    }
    selected = [str(ref_id or "").strip() for ref_id in payload.get("selected_reference_ids") or []]
    if len(selected) != len(reference_nodes) or set(selected) != set(reference_nodes):
        raise ValueError(f"selected references do not equal all figure/table references: {key}")

    missing: list[str] = []
    for ref_id, node in reference_nodes.items():
        attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        caption = str(node.get("caption_text") or attrs.get("caption_text") or "").strip()
        if not caption:
            missing.append(ref_id)
    if missing:
        raise ValueError(f"missing captions for {key}: {', '.join(missing)}")
    return len(reference_nodes), selected


def _load_expected_samples(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected: dict[str, dict[str, str]] = {}
    for row in rows:
        key = str(row.get("key") or "").strip()
        if not key or key in expected:
            raise ValueError(f"invalid or duplicate benchmark key: {key!r}")
        expected[key] = {str(k): str(v or "") for k, v in row.items() if k is not None}
    return expected


def _index_benchmark_qa(benchmark_root: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = defaultdict(list)
    for qa_path in sorted(benchmark_root.rglob("multihop_qa_output.json")):
        relative = qa_path.relative_to(benchmark_root)
        if len(relative.parts) < 4:
            continue
        discipline = relative.parts[0]
        payload = _read_json(qa_path)
        key = _payload_key(payload, discipline=discipline, candidate_id=qa_path.parent.name)
        index[key].append(qa_path)
    return index


def _resolve_source(
    record: dict[str, Any],
    *,
    key: str,
    qa_index: dict[str, list[Path]],
) -> tuple[Path, str]:
    recorded_path = Path(str(record.get("qa_json") or "")).expanduser()
    if recorded_path.is_file():
        return recorded_path.resolve(), "recorded_path"
    candidates = qa_index.get(key) or []
    if not candidates:
        raise FileNotFoundError(f"cannot resolve QA JSON for {key}")
    if len(candidates) > 1:
        contents = {path.read_bytes() for path in candidates}
        if len(contents) > 1:
            raise ValueError(f"ambiguous QA JSON sources for {key}: {len(candidates)}")
    return candidates[0].resolve(), "benchmark_index"


def stage_caption_benchmark(
    *,
    sample_list: Path,
    canonical_run_root: Path,
    benchmark_qa_root: Path,
    output_dir: Path,
    expected_count: int,
    expected_reference_count: int,
) -> dict[str, Any]:
    expected = _load_expected_samples(sample_list)
    if len(expected) != expected_count:
        raise ValueError(f"expected {expected_count} benchmark rows, found {len(expected)}")
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    qa_index = _index_benchmark_qa(benchmark_qa_root)
    records = sorted(canonical_run_root.rglob("run_record.json"))
    if len(records) != expected_count:
        raise ValueError(f"expected {expected_count} canonical run records, found {len(records)}")

    staged_rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    discipline_counts: Counter[str] = Counter()
    resolution_counts: Counter[str] = Counter()
    reference_count = 0
    for record_path in records:
        relative = record_path.relative_to(canonical_run_root)
        if len(relative.parts) < 4:
            raise ValueError(f"unexpected canonical run layout: {record_path}")
        discipline, article_dirname, candidate_id = relative.parts[:3]
        article = extract_article_id_from_dirname(article_dirname)
        record = _read_json(record_path)
        candidate_id = str(record.get("candidate_id") or candidate_id).strip()
        key = _sample_key(discipline, article, candidate_id)
        if key not in expected:
            raise ValueError(f"canonical run sample is absent from benchmark list: {key}")
        if key in seen_keys:
            raise ValueError(f"duplicate canonical run sample: {key}")

        source_path, resolution = _resolve_source(record, key=key, qa_index=qa_index)
        payload = _read_json(source_path)
        payload_key = _payload_key(payload, discipline=discipline, candidate_id=candidate_id)
        if payload_key != key:
            raise ValueError(f"resolved QA key mismatch: expected {key}, got {payload_key}")
        sample_reference_count, reference_ids = _validate_captions(payload, key=key)

        destination = output_dir / discipline / article_dirname / candidate_id / "multihop_qa_output.json"
        staged_rows.append(
            {
                "key": key,
                "discipline": discipline,
                "article": article,
                "candidate_id": candidate_id,
                "source_qa_json": str(source_path),
                "source_resolution": resolution,
                "staged_qa_json": str(destination.resolve()),
                "reference_count": sample_reference_count,
                "reference_ids": reference_ids,
            }
        )
        seen_keys.add(key)
        discipline_counts[discipline] += 1
        resolution_counts[resolution] += 1
        reference_count += sample_reference_count

    missing_keys = sorted(set(expected) - seen_keys)
    if missing_keys:
        raise ValueError(f"benchmark samples missing from canonical run: {len(missing_keys)}")
    if reference_count != expected_reference_count:
        raise ValueError(f"expected {expected_reference_count} references, found {reference_count}")

    for row in staged_rows:
        destination = Path(row["staged_qa_json"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(row["source_qa_json"], destination)

    manifest = {
        "sample_list": str(sample_list.resolve()),
        "canonical_run_root": str(canonical_run_root.resolve()),
        "benchmark_qa_root": str(benchmark_qa_root.resolve()),
        "output_dir": str(output_dir.resolve()),
        "sample_count": len(staged_rows),
        "reference_count": reference_count,
        "missing_caption_count": 0,
        "discipline_counts": dict(sorted(discipline_counts.items())),
        "source_resolution_counts": dict(sorted(resolution_counts.items())),
        "samples": staged_rows,
    }
    (output_dir / "caption_benchmark_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-list",
        type=Path,
        default=Path("data/output/bench_list/sci_mmr_235_sample_list.csv"),
    )
    parser.add_argument(
        "--canonical-run-root",
        type=Path,
        default=Path("data/output/run/canonical_run"),
    )
    parser.add_argument("--benchmark-qa-root", type=Path, default=Path("data/output/qa/benchmark"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/output/qa/sci_mmr_235_caption_input"),
    )
    parser.add_argument("--expected-count", type=int, default=235)
    parser.add_argument("--expected-reference-count", type=int, default=570)
    return parser


def main(argv: list[str] | None = None) -> int:
    ns = build_parser().parse_args(argv)
    manifest = stage_caption_benchmark(
        sample_list=ns.sample_list.expanduser().resolve(),
        canonical_run_root=ns.canonical_run_root.expanduser().resolve(),
        benchmark_qa_root=ns.benchmark_qa_root.expanduser().resolve(),
        output_dir=ns.output_dir.expanduser().resolve(),
        expected_count=ns.expected_count,
        expected_reference_count=ns.expected_reference_count,
    )
    print(json.dumps({key: value for key, value in manifest.items() if key != "samples"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
