#!/usr/bin/env python3
"""Prepare a deterministic random manual-review root from 0608_output vlm papers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DEFAULT_BASE_SEED = 20260610
DEFAULT_SAMPLE_SIZE = 25


@dataclass(frozen=True)
class VlmPaper:
    discipline: str
    paper_id: str
    vlm_dir: Path
    content_list_path: Path
    origin_pdf_path: Path


def _candidate_content_list_path(vlm_dir: Path) -> Path | None:
    matches = sorted(vlm_dir.glob("*_content_list_v2.json"))
    if matches:
        return matches[0].resolve()
    fallback = vlm_dir / "content_list_v2.json"
    if fallback.is_file():
        return fallback.resolve()
    return None


def _candidate_origin_pdf_path(vlm_dir: Path) -> Path | None:
    matches = sorted(vlm_dir.glob("*_origin.pdf"))
    if matches:
        return matches[0].resolve()
    fallback = vlm_dir / "origin.pdf"
    if fallback.is_file():
        return fallback.resolve()
    return None


def scan_vlm_papers(input_root: Path, disciplines: Iterable[str] | None = None) -> dict[str, list[VlmPaper]]:
    root = input_root.expanduser().resolve()
    requested = {str(item).strip() for item in (disciplines or []) if str(item).strip()}
    papers_by_discipline: dict[str, list[VlmPaper]] = {}

    for discipline_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        discipline = discipline_dir.name
        if requested and discipline not in requested:
            continue
        papers: list[VlmPaper] = []
        for paper_dir in sorted(path for path in discipline_dir.iterdir() if path.is_dir()):
            vlm_dir = paper_dir / "vlm"
            if not vlm_dir.is_dir():
                continue
            content_list_path = _candidate_content_list_path(vlm_dir)
            origin_pdf_path = _candidate_origin_pdf_path(vlm_dir)
            if content_list_path is None or origin_pdf_path is None:
                continue
            papers.append(
                VlmPaper(
                    discipline=discipline,
                    paper_id=paper_dir.name,
                    vlm_dir=vlm_dir.resolve(),
                    content_list_path=content_list_path,
                    origin_pdf_path=origin_pdf_path,
                )
            )
        if papers:
            papers_by_discipline[discipline] = papers
    return papers_by_discipline


def _discipline_seed(base_seed: int, discipline: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{discipline}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def sample_papers_by_discipline(
    papers_by_discipline: dict[str, list[VlmPaper]],
    *,
    sample_size: int,
    base_seed: int,
) -> dict[str, list[VlmPaper]]:
    if sample_size < 1:
        raise ValueError("sample_size must be >= 1")

    selected: dict[str, list[VlmPaper]] = {}
    for discipline in sorted(papers_by_discipline):
        ordered = sorted(papers_by_discipline[discipline], key=lambda paper: paper.paper_id)
        if len(ordered) < sample_size:
            raise ValueError(
                f"discipline {discipline!r} has only {len(ordered)} reviewable papers, fewer than sample_size={sample_size}"
            )
        rng = random.Random(_discipline_seed(base_seed, discipline))
        chosen = rng.sample(ordered, sample_size)
        selected[discipline] = chosen
    return selected


def _remove_existing(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
        return
    if path.is_dir():
        shutil.rmtree(path)


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _materialize_file(dest_path: Path, source_path: Path) -> None:
    _ensure_parent(dest_path)
    if dest_path.exists() or dest_path.is_symlink():
        _remove_existing(dest_path)
    try:
        os.link(source_path, dest_path)
    except OSError:
        shutil.copy2(source_path, dest_path)


def _materialize_review_root(
    selected_by_discipline: dict[str, list[VlmPaper]],
    *,
    review_root: Path,
    overwrite: bool,
) -> None:
    if review_root.exists():
        if not overwrite:
            raise ValueError(f"review_root already exists: {review_root}")
        _remove_existing(review_root)
    review_root.mkdir(parents=True, exist_ok=True)

    for discipline, papers in selected_by_discipline.items():
        for paper in papers:
            paper_dir = review_root / discipline / paper.paper_id
            paper_dir.mkdir(parents=True, exist_ok=True)
            _materialize_file(paper_dir / "content_list_v2.json", paper.content_list_path)
            _materialize_file(paper_dir / "origin.pdf", paper.origin_pdf_path)


def _manifest_payload(
    selected_by_discipline: dict[str, list[VlmPaper]],
    *,
    input_root: Path,
    review_root: Path,
    sample_size: int,
    base_seed: int,
    available_counts: dict[str, int],
) -> dict[str, Any]:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_root": str(input_root),
        "review_root": str(review_root),
        "sample_size": int(sample_size),
        "base_seed": int(base_seed),
        "manual_ref_review_command": (
            "python -m scimmr.construction manual-ref-review "
            f"--root {review_root}"
        ),
        "disciplines": {
            discipline: {
                "source_count": int(available_counts[discipline]),
                "selected_count": len(papers),
                "sample_seed": _discipline_seed(base_seed, discipline),
                "selected_papers": [
                    {
                        "paper_id": paper.paper_id,
                        "vlm_dir": str(paper.vlm_dir),
                        "content_list_path": str(paper.content_list_path),
                        "origin_pdf_path": str(paper.origin_pdf_path),
                    }
                    for paper in papers
                ],
            }
            for discipline, papers in sorted(selected_by_discipline.items())
        },
    }


def _write_manifest(manifest_path: Path, payload: dict[str, Any], *, overwrite: bool) -> None:
    if manifest_path.exists() and not overwrite:
        raise ValueError(f"manifest_path already exists: {manifest_path}")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare_manual_ref_random_sample(
    *,
    input_root: Path,
    manifest_path: Path,
    review_root: Path,
    sample_size: int,
    base_seed: int,
    disciplines: Iterable[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    resolved_input_root = input_root.expanduser().resolve()
    if not resolved_input_root.is_dir():
        raise ValueError(f"input_root does not exist or is not a directory: {resolved_input_root}")

    papers_by_discipline = scan_vlm_papers(resolved_input_root, disciplines=disciplines)
    if not papers_by_discipline:
        raise ValueError(f"no reviewable vlm papers found under {resolved_input_root}")

    selected_by_discipline = sample_papers_by_discipline(
        papers_by_discipline,
        sample_size=sample_size,
        base_seed=base_seed,
    )
    resolved_review_root = review_root.expanduser().resolve()
    resolved_manifest_path = manifest_path.expanduser().resolve()
    _materialize_review_root(selected_by_discipline, review_root=resolved_review_root, overwrite=overwrite)
    payload = _manifest_payload(
        selected_by_discipline,
        input_root=resolved_input_root,
        review_root=resolved_review_root,
        sample_size=sample_size,
        base_seed=base_seed,
        available_counts={
            discipline: len(papers)
            for discipline, papers in papers_by_discipline.items()
        },
    )
    _write_manifest(resolved_manifest_path, payload, overwrite=overwrite)
    return {
        "input_root": str(resolved_input_root),
        "review_root": str(resolved_review_root),
        "manifest_path": str(resolved_manifest_path),
        "sample_size": int(sample_size),
        "base_seed": int(base_seed),
        "selected_counts": {
            discipline: len(papers)
            for discipline, papers in sorted(selected_by_discipline.items())
        },
    }


def _default_manifest_path(input_root: Path, *, sample_size: int, base_seed: int) -> Path:
    return input_root / f"manual_ref_random{sample_size}_seed{base_seed}_manifest.json"


def _default_review_root(input_root: Path, *, sample_size: int, base_seed: int) -> Path:
    return input_root / f"manual_ref_random{sample_size}_seed{base_seed}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample deterministic random papers from 0608_output and materialize a manual-ref-review root.",
    )
    parser.add_argument("--input-root", required=True, help="Root like data/paper_inputs/0608_output")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE, help="Papers per discipline")
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED, help="Base random seed")
    parser.add_argument("--manifest-path", default="", help="Manifest JSON path")
    parser.add_argument("--review-root", default="", help="Review root directory path")
    parser.add_argument("--discipline", action="append", default=[], help="Optional discipline filter; repeatable")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing manifest/review root")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(argv)
    input_root = Path(str(ns.input_root)).expanduser().resolve()
    manifest_path = (
        Path(str(ns.manifest_path)).expanduser().resolve()
        if str(ns.manifest_path).strip()
        else _default_manifest_path(input_root, sample_size=int(ns.sample_size), base_seed=int(ns.base_seed))
    )
    review_root = (
        Path(str(ns.review_root)).expanduser().resolve()
        if str(ns.review_root).strip()
        else _default_review_root(input_root, sample_size=int(ns.sample_size), base_seed=int(ns.base_seed))
    )
    summary = prepare_manual_ref_random_sample(
        input_root=input_root,
        manifest_path=manifest_path,
        review_root=review_root,
        sample_size=int(ns.sample_size),
        base_seed=int(ns.base_seed),
        disciplines=ns.discipline,
        overwrite=bool(ns.overwrite),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
