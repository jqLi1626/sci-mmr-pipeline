"""Bundle helpers for distributing manual reference review work."""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from scimmr.construction.manual_ref_review import _paper_ids_for_shard
from scimmr.construction.shared.manual_reference_candidates import (
    MANUAL_REFERENCE_DIRNAME,
    find_origin_pdf,
)


BUNDLE_VERSION = 1
ASSIGNMENT_BUNDLE_TYPE = "manual_ref_assignment"
RESULTS_BUNDLE_TYPE = "manual_ref_results"


@dataclass(frozen=True)
class ReviewBundlePaper:
    paper_id: str
    paper_dir: Path
    content_list_path: Path
    pdf_path: Path


def _scan_reviewable_papers(root: Path) -> dict[str, ReviewBundlePaper]:
    papers: dict[str, ReviewBundlePaper] = {}
    for content_list_path in sorted(root.glob("**/content_list_v2.json")):
        paper_dir = content_list_path.resolve().parent
        pdf_path = find_origin_pdf(paper_dir)
        if pdf_path is None:
            continue
        paper_id = str(paper_dir.relative_to(root))
        papers[paper_id] = ReviewBundlePaper(
            paper_id=paper_id,
            paper_dir=paper_dir,
            content_list_path=content_list_path.resolve(),
            pdf_path=pdf_path,
        )
    return papers


def _paper_bundle_dir(paper_id: str) -> PurePosixPath:
    return PurePosixPath(*Path(paper_id).parts)


def _write_json_to_zip(zf: zipfile.ZipFile, arcname: str, payload: dict) -> None:
    zf.writestr(arcname, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _zip_add_tree(zf: zipfile.ZipFile, source_dir: Path, arc_prefix: PurePosixPath) -> int:
    count = 0
    if not source_dir.is_dir():
        return count
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(source_dir)
        zf.write(path, arcname=str(arc_prefix / rel.as_posix()))
        count += 1
    return count


def export_manual_reference_assignment_bundle(
    root: Path,
    out_path: Path,
    *,
    shard_index: int = 1,
    shard_count: int = 1,
) -> dict[str, object]:
    resolved_root = root.expanduser().resolve()
    papers = _scan_reviewable_papers(resolved_root)
    if not papers:
        raise ValueError(f"no reviewable papers found under {resolved_root}")

    selected_ids = _paper_ids_for_shard(list(papers), shard_index=shard_index, shard_count=shard_count)
    if not selected_ids:
        raise ValueError(f"no reviewable papers found under {resolved_root} for shard {shard_index}/{shard_count}")

    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_papers: list[dict[str, object]] = []
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for paper_id in selected_ids:
            paper = papers[paper_id]
            bundle_dir = _paper_bundle_dir(paper_id)
            zf.write(paper.content_list_path, arcname=str(bundle_dir / paper.content_list_path.name))
            zf.write(paper.pdf_path, arcname=str(bundle_dir / paper.pdf_path.name))
            review_dir = paper.paper_dir / MANUAL_REFERENCE_DIRNAME
            existing_review_files = _zip_add_tree(zf, review_dir, bundle_dir / MANUAL_REFERENCE_DIRNAME)
            manifest_papers.append(
                {
                    "paper_id": paper.paper_id,
                    "content_list": str((bundle_dir / paper.content_list_path.name).as_posix()),
                    "pdf": str((bundle_dir / paper.pdf_path.name).as_posix()),
                    "has_existing_review": bool(existing_review_files),
                }
            )

        _write_json_to_zip(
            zf,
            "manifest.json",
            {
                "bundle_type": ASSIGNMENT_BUNDLE_TYPE,
                "bundle_version": BUNDLE_VERSION,
                "root_dirname": resolved_root.name,
                "shard_index": int(shard_index),
                "shard_count": int(shard_count),
                "paper_count": len(manifest_papers),
                "papers": manifest_papers,
            },
        )

    return {
        "bundle_path": str(out_path),
        "paper_count": len(manifest_papers),
        "shard_index": int(shard_index),
        "shard_count": int(shard_count),
    }


def pack_manual_reference_review_results(root: Path, out_path: Path) -> dict[str, object]:
    resolved_root = root.expanduser().resolve()
    papers = _scan_reviewable_papers(resolved_root)
    if not papers:
        raise ValueError(f"no reviewable papers found under {resolved_root}")

    out_path = out_path.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_papers: list[dict[str, object]] = []
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for paper_id in sorted(papers):
            paper = papers[paper_id]
            review_dir = paper.paper_dir / MANUAL_REFERENCE_DIRNAME
            review_file_count = _zip_add_tree(zf, review_dir, _paper_bundle_dir(paper_id) / MANUAL_REFERENCE_DIRNAME)
            if review_file_count <= 0:
                continue
            manifest_papers.append(
                {
                    "paper_id": paper.paper_id,
                    "review_dir": str((_paper_bundle_dir(paper.paper_id) / MANUAL_REFERENCE_DIRNAME).as_posix()),
                    "file_count": review_file_count,
                }
            )

        _write_json_to_zip(
            zf,
            "manifest.json",
            {
                "bundle_type": RESULTS_BUNDLE_TYPE,
                "bundle_version": BUNDLE_VERSION,
                "paper_count": len(manifest_papers),
                "papers": manifest_papers,
            },
        )

    return {
        "bundle_path": str(out_path),
        "paper_count": len(manifest_papers),
    }


def _load_bundle_manifest(bundle_path: Path) -> dict:
    with zipfile.ZipFile(bundle_path, "r") as zf:
        try:
            raw = json.loads(zf.read("manifest.json").decode("utf-8"))
        except KeyError as exc:
            raise ValueError(f"bundle missing manifest.json: {bundle_path}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"bundle manifest must be a JSON object: {bundle_path}")
    return raw


def _safe_extract_review_dir(
    zf: zipfile.ZipFile,
    *,
    paper_id: str,
    scratch_root: Path,
) -> int:
    prefix = (_paper_bundle_dir(paper_id) / MANUAL_REFERENCE_DIRNAME).as_posix() + "/"
    extracted = 0
    for member in zf.infolist():
        filename = member.filename
        if not filename.startswith(prefix) or filename.endswith("/"):
            continue
        rel_name = filename[len(prefix):]
        rel_path = PurePosixPath(rel_name)
        if not rel_path.parts or any(part in {"", ".", ".."} for part in rel_path.parts):
            raise ValueError(f"invalid bundle entry for paper {paper_id}: {filename}")
        target_path = scratch_root.joinpath(*rel_path.parts)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(member, "r") as src, target_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        extracted += 1
    return extracted


def import_manual_reference_review_results(
    root: Path,
    bundle_path: Path,
    *,
    overwrite: bool = False,
) -> dict[str, object]:
    resolved_root = root.expanduser().resolve()
    if not resolved_root.is_dir():
        raise ValueError(f"root does not exist or is not a directory: {resolved_root}")

    bundle_path = bundle_path.expanduser().resolve()
    if not bundle_path.is_file():
        raise ValueError(f"bundle does not exist or is not a file: {bundle_path}")

    manifest = _load_bundle_manifest(bundle_path)
    if str(manifest.get("bundle_type") or "").strip() != RESULTS_BUNDLE_TYPE:
        raise ValueError(f"bundle is not a manual review results bundle: {bundle_path}")

    raw_papers = manifest.get("papers")
    if not isinstance(raw_papers, list):
        raise ValueError(f"bundle manifest papers must be a list: {bundle_path}")

    paper_ids = []
    for row in raw_papers:
        if not isinstance(row, dict):
            continue
        paper_id = str(row.get("paper_id") or "").strip()
        if paper_id:
            paper_ids.append(paper_id)
    paper_ids = sorted(dict.fromkeys(paper_ids))
    if not paper_ids:
        return {"bundle_path": str(bundle_path), "paper_count": 0, "imported_papers": []}

    conflicts = [
        paper_id
        for paper_id in paper_ids
        if (resolved_root / paper_id / MANUAL_REFERENCE_DIRNAME).exists() and not overwrite
    ]
    if conflicts:
        raise ValueError(
            "refusing to overwrite existing manual review outputs for: " + ", ".join(conflicts)
        )

    imported: list[str] = []
    with zipfile.ZipFile(bundle_path, "r") as zf:
        for paper_id in paper_ids:
            paper_dir = resolved_root / paper_id
            if not paper_dir.is_dir():
                raise ValueError(f"paper from bundle does not exist under root: {paper_id}")
            target_dir = paper_dir / MANUAL_REFERENCE_DIRNAME
            with tempfile.TemporaryDirectory() as tmpdir:
                scratch_dir = Path(tmpdir)
                extracted = _safe_extract_review_dir(zf, paper_id=paper_id, scratch_root=scratch_dir)
                if extracted <= 0:
                    continue
                if overwrite and target_dir.exists():
                    shutil.rmtree(target_dir)
                target_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(scratch_dir, target_dir, dirs_exist_ok=False)
            imported.append(paper_id)

    return {
        "bundle_path": str(bundle_path),
        "paper_count": len(imported),
        "imported_papers": imported,
    }
