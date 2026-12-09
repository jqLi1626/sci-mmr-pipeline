"""Flatten ``paper_inputs/other/<article>/vlm`` into the article root."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/paper_inputs/other"),
        help="Root directory that contains other/<article>/vlm layouts.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print planned moves without modifying files.",
    )
    return parser.parse_args()


def _standard_name(article: str, source_name: str) -> str:
    prefix = f"{article}_"
    if source_name.startswith(prefix):
        return source_name[len(prefix):]
    return source_name


def _move_entry(source: Path, target: Path, *, dry_run: bool) -> str:
    if target.exists():
        if target.resolve() == source.resolve():
            return "skipped"
        raise FileExistsError(f"target already exists: {target}")
    if dry_run:
        return "planned"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(target))
    return "moved"


def standardize_article_dir(article_dir: Path, *, dry_run: bool = False) -> dict[str, int]:
    article = article_dir.name
    legacy_dir = article_dir / "vlm"
    stats = {"planned": 0, "moved": 0, "skipped": 0}
    if not legacy_dir.is_dir():
        return stats

    for source in sorted(legacy_dir.iterdir()):
        target = article_dir / _standard_name(article, source.name)
        result = _move_entry(source, target, dry_run=dry_run)
        stats[result] += 1

    if dry_run:
        return stats

    remaining = list(legacy_dir.iterdir())
    if remaining:
        raise RuntimeError(f"vlm directory is not empty after migration: {legacy_dir}")
    legacy_dir.rmdir()
    return stats


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        raise SystemExit(f"other root does not exist: {root}")

    article_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    totals = {"planned": 0, "moved": 0, "skipped": 0, "articles": 0}
    for article_dir in article_dirs:
        stats = standardize_article_dir(article_dir, dry_run=bool(args.dry_run))
        if sum(stats.values()) == 0:
            continue
        totals["articles"] += 1
        for key in ("planned", "moved", "skipped"):
            totals[key] += stats[key]
        print(
            f"{article_dir.name}: planned={stats['planned']} moved={stats['moved']} skipped={stats['skipped']}"
        )

    print(
        f"articles={totals['articles']} planned={totals['planned']} "
        f"moved={totals['moved']} skipped={totals['skipped']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
