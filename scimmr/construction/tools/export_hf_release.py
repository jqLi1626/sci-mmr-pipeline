#!/usr/bin/env python3
"""Prepare a local Hugging Face release candidate for Sci-MMR 235."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import unicodedata
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


PACKAGE_ROOT = "bench_v2_235_difficulty_property_handoff_20260721"
EXPECTED = {
    "samples": 235,
    "articles": 170,
    "references": 570,
    "evidence_nodes": 897,
    "claim_nodes": 501,
    "established_basis_nodes": 148,
    "reasoning_steps": 1398,
    "media": 506,
}
TABLES = {
    "samples": "data/samples.csv",
    "references": "data/references.csv",
    "evidence_nodes": "data/evidence_nodes.csv",
    "claim_nodes": "data/claim_nodes.csv",
    "established_basis_nodes": "data/established_basis_nodes.csv",
    "reasoning_steps": "data/reasoning_steps.csv",
    "media_manifest": "media_manifest.csv",
}
JSON_COLUMNS = {
    "response_requirements_json",
    "selected_reference_ids_json",
    "source_reference_ids_json",
    "source_reference_types_json",
    "key_region_bbox_json",
    "supporter_ids_json",
    "descendant_reference_ids_json",
    "attributes_json",
    "source_node_ids_json",
    "source_basis_ids_json",
    "dependency_step_ids_json",
}
NUL_SENTINEL = "\ue000"

# These two public question strings use standard scientific notation after
# normalization of their source records.
PUBLIC_NOTATION_NORMALIZATIONS = {
    "physics::2404.03001v4::candidate_04": {"Lyαʥ": "Lyα"},
    "physics::phase5_oa_20260612__0028::candidate_01": {"�-point": "Γ-point"},
}


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-media", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _read_csv(archive: zipfile.ZipFile, relative: str) -> list[dict[str, str]]:
    raw = archive.read(f"{PACKAGE_ROOT}/{relative}").decode("utf-8", errors="replace")
    # Keep the position of NUL bytes through CSV parsing so a following hex
    # pair can still be interpreted as scientific notation.
    raw = raw.replace("\x00", NUL_SENTINEL)
    return [dict(row) for row in csv.DictReader(io.StringIO(raw))]


def _json_cell(value: Any, default: Any) -> Any:
    if value is None or value == "":
        return default
    if isinstance(value, (dict, list)):
        return value
    return json.loads(value)


def _clean_value(
    value: Any,
    stats: Counter[str],
    affected_tasks: set[str],
    *,
    task_id: str = "",
    field: str = "",
) -> Any:
    if isinstance(value, dict):
        return {
            _clean_value(key, stats, affected_tasks, task_id=task_id, field=field): _clean_value(
                item, stats, affected_tasks, task_id=task_id, field=field
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_clean_value(item, stats, affected_tasks, task_id=task_id, field=field) for item in value]
    if not isinstance(value, str):
        return value

    text = (
        unicodedata.normalize("NFC", value)
        .replace("\ufeff", "")
        .replace("\u200b", "")
        .replace(NUL_SENTINEL, "\x00")
    )

    def compact_escape(match: re.Match[str]) -> str:
        codepoint = (ord(match.group(1)) << 8) | int(match.group(2), 16)
        if codepoint < 0x20:
            return match.group(0)
        stats["normalized_unicode_sequences"] += 1
        return chr(codepoint)

    text = re.sub(r"([\x00-\x08\x0b\x0c\x0e-\x1f])([0-9a-fA-F]{2})", compact_escape, text)
    cleaned: list[str] = []
    control_count = 0
    for char in text:
        codepoint = ord(char)
        if codepoint < 0x20 and char not in "\t\n\r":
            cleaned.append("�")
            control_count += 1
        elif 0x7F <= codepoint <= 0x9F:
            cleaned.append("�")
            control_count += 1
        else:
            cleaned.append(char)
    if control_count:
        stats["unresolved_control_characters"] += control_count
        if task_id:
            affected_tasks.add(task_id)
        stats[f"affected_field::{field or 'unknown'}"] += 1
    return "".join(cleaned).strip()


def _clean_row(row: dict[str, str], stats: Counter[str], affected_tasks: set[str]) -> dict[str, Any]:
    task_id = str(row.get("key") or "")
    cleaned = {
        key: _clean_value(value, stats, affected_tasks, task_id=task_id, field=key)
        for key, value in row.items()
    }
    for key in JSON_COLUMNS & cleaned.keys():
        if not cleaned[key]:
            continue
        cleaned[key] = _clean_value(
            _json_cell(cleaned[key], cleaned[key]),
            stats,
            affected_tasks,
            task_id=task_id,
            field=key,
        )
    if "question_text" in cleaned:
        for old, new in PUBLIC_NOTATION_NORMALIZATIONS.get(task_id, {}).items():
            cleaned["question_text"] = cleaned["question_text"].replace(old, new)
    return cleaned


def _clean_graphs(archive: zipfile.ZipFile, stats: Counter[str], affected_tasks: set[str]) -> list[dict[str, Any]]:
    path = f"{PACKAGE_ROOT}/data/graphs.jsonl"
    graphs: list[dict[str, Any]] = []
    for line in archive.read(path).decode("utf-8", errors="replace").splitlines():
        if line.strip():
            graph = json.loads(line)
            task_id = str(graph.get("key") or "")
            graphs.append(_clean_value(graph, stats, affected_tasks, task_id=task_id, field="graph"))
    return graphs


def _identifier_info(article_id: str) -> tuple[str, str | None]:
    value = article_id.strip()
    if re.fullmatch(r"10\.\d{4,9}/.+", value):
        return "doi", f"https://doi.org/{value}"
    if re.fullmatch(r"10\.1101_\d{4}\.\d{2}\.\d{2}\.\d+", value):
        return "doi", f"https://doi.org/{value.replace('10.1101_', '10.1101/', 1)}"
    if re.fullmatch(r"PMC\d+", value, flags=re.IGNORECASE):
        return "pmc", f"https://pmc.ncbi.nlm.nih.gov/articles/{value.upper()}/"
    if re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", value):
        return "arxiv", f"https://arxiv.org/abs/{value}"
    return "title", None


def _source_manifest(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in samples:
        grouped[(str(row["discipline"]), str(row["article"]))].append(row)
    result: list[dict[str, Any]] = []
    for (discipline, article_id), rows in sorted(grouped.items()):
        identifier_type, source_url = _identifier_info(article_id)
        result.append(
            {
                "article_group_id": rows[0]["article_group_id"],
                "discipline": discipline,
                "article_id": article_id,
                "identifier_type": identifier_type,
                "source_url": source_url,
                "task_count": len(rows),
                "license_status": "review_required",
                "media_redistribution_status": "review_required",
            }
        )
    return result


def _assign_release_ids(
    samples: list[dict[str, Any]],
    tables: dict[str, list[dict[str, Any]]],
    graphs: list[dict[str, Any]],
    sources: list[dict[str, Any]],
) -> None:
    article_ids: dict[str, str] = {}
    group_ids: dict[str, str] = {}
    task_ids: dict[str, str] = {}
    for row in samples:
        group = row["article_group_id"]
        article_id = article_ids.setdefault(group, f"article_{len(article_ids) + 1:04d}")
        group_id = f"{row['discipline']}::{article_id}"
        group_ids[group] = group_id
        task_ids[row["key"]] = f"{group_id}::{row['candidate_id']}"
    for row in sources:
        group = row["article_group_id"]
        row["article_id"] = article_ids[group]
        row["article_group_id"] = group_ids[group]
    for row in samples:
        group = row["article_group_id"]
        row["article"] = article_ids[group]
        row["article_group_id"] = group_ids[group]
        row["key"] = task_ids[row["key"]]
    for rows in [*tables.values(), graphs]:
        for row in rows:
            row["key"] = task_ids[row["key"]]


def _reference_rows(rows: list[dict[str, Any]], *, public: bool, include_media: bool) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in rows:
        media_path = row.get("media_path") or None
        result.append(
            {
                "task_id": row.get("key", ""),
                "reference_use_index": int(row.get("reference_use_index") or 0),
                "reference_id": row.get("reference_id", ""),
                "reference_type": row.get("reference_type", ""),
                "linked_evidence_node_count": int(row.get("linked_evidence_node_count") or 0),
                "caption": row.get("caption_text", ""),
                "citation_hint": row.get("citation_hint", ""),
                "media_id": row.get("media_id", ""),
                "media_path": None if public or not include_media else media_path,
                "media_available": bool(not public and include_media),
                "media_release_status": "review_required",
                "image_width": int(row.get("image_width") or 0),
                "image_height": int(row.get("image_height") or 0),
                "image_format": row.get("image_format", ""),
                "image_bytes": int(row.get("image_bytes") or 0),
                "manual_subfigure_count": int(row.get("manual_subfigure_count") or 0),
            }
        )
    return result


def _tasks(samples: list[dict[str, Any]], references: list[dict[str, Any]], *, restricted: bool) -> list[dict[str, Any]]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for reference in references:
        by_task[str(reference["task_id"])].append(reference)
    result: list[dict[str, Any]] = []
    for row in samples:
        task_id = str(row["key"])
        item: dict[str, Any] = {
            "id": task_id,
            "article_id": row["article"],
            "candidate_id": row["candidate_id"],
            "article_group_id": row["article_group_id"],
            "discipline": row["discipline"],
            "primary_subfield": row["primary_subfield"],
            "fine_subfield": row["fine_subfield"],
            "material_type": row["material_type"],
            "difficulty_band": row["difficulty_band"],
            "question": str(row["question_text"]),
            "response_requirements": _json_cell(row["response_requirements_json"], {}),
            "reference_ids": _json_cell(row["selected_reference_ids_json"], []),
            "references": by_task.get(task_id, []),
        }
        if restricted:
            item.update(
                {
                    "gold_answer": row["gold_answer"],
                    "reasoning_outline": row["reasoning_outline"],
                    "focal_claim_id": row["focal_claim_id"],
                }
            )
        result.append(item)
    return result


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _release_record(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _release_record(child) for key, child in value.items() if key != "visual_support_status"}
    if isinstance(value, list):
        return [_release_record(child) for child in value]
    return value


def _write_pipeline_qa(
    root: Path,
    tasks: list[dict[str, Any]],
    graphs: list[dict[str, Any]],
    reasoning_steps: list[dict[str, Any]],
) -> None:
    """Write annotated tasks in the format consumed by inference and evaluation."""
    graph_by_task = {graph["key"]: graph for graph in graphs}
    steps_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in reasoning_steps:
        step = {key: value for key, value in row.items() if key != "key"}
        step["step"] = int(step["step"])
        for key in list(step):
            if key.endswith("_json"):
                step[key.removesuffix("_json")] = step.pop(key)
        if isinstance(step.get("requires_all_inputs"), str):
            step["requires_all_inputs"] = step["requires_all_inputs"].lower() == "true"
        steps_by_task[row["key"]].append(step)
    article_indices: dict[str, int] = {}
    for task in tasks:
        article_group = task["article_group_id"]
        article_index = article_indices.setdefault(article_group, len(article_indices) + 1)
        candidate_id = task["candidate_id"]
        if not re.fullmatch(r"candidate_[A-Za-z0-9_-]+", candidate_id):
            raise ValueError(f"invalid candidate directory name: {candidate_id}")
        # Candidates from one paper share the article directory used by batch execution.
        path = root / "qa" / f"article_{article_index:04d}" / candidate_id / "multihop_qa_output.json"
        graph = _release_record(graph_by_task[task["id"]])
        references = {row["reference_id"]: row for row in task["references"]}
        for node in graph["nodes"]:
            if node["id"] not in references:
                continue
            reference = references[node["id"]]
            media_path = reference.get("media_path")
            node["media_path"] = os.path.relpath(root / media_path, path.parent) if media_path else ""
            node["caption_text"] = reference["caption"]
        steps = sorted(steps_by_task.get(task["id"], []), key=lambda step: step["step"])
        plan = {
            "preferred_claim_id": task["focal_claim_id"],
            "preferred_claim_label": next(
                (node.get("label", "") for node in graph["nodes"] if node["id"] == task["focal_claim_id"]),
                "",
            ),
            "steps": steps,
        }
        payload = {
            "article_id": task["article_id"],
            "discipline": task["discipline"],
            "candidate_id": task["candidate_id"],
            "focal_claim_id": task["focal_claim_id"],
            "selected_reference_ids": task["reference_ids"],
            "llm_question": {
                "question": task["question"],
                "response_requirements": task["response_requirements"],
            },
            "llm_standard_answer": {
                "answer": task["gold_answer"],
                "reasoning_outline": task["reasoning_outline"],
            },
            "subgraph": {"nodes": graph["nodes"], "edges": graph["edges"]},
            "gold_derivation": {
                "witness_node_ids": [node["id"] for node in graph["nodes"]],
                "preferred_claim_execution_plan": plan,
            },
            "llm_question_planner": {
                "evidence_dialogues": [step for step in steps if step.get("step_kind") == "observation"],
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _copy_media(archive: zipfile.ZipFile, target_root: Path) -> int:
    count = 0
    prefix = f"{PACKAGE_ROOT}/media/"
    for info in sorted(archive.infolist(), key=lambda item: item.filename):
        if not info.filename.startswith(prefix) or info.is_dir():
            continue
        relative = Path(info.filename[len(PACKAGE_ROOT) + 1 :])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe media path: {relative}")
        if relative.parts and relative.parts[0] == "media":
            relative = Path(*relative.parts[1:])
        target = target_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(info) as source, target.open("wb") as sink:
            shutil.copyfileobj(source, sink)
        count += 1
    return count


def _write_csv(path: Path, fields: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _scan_text(root: Path) -> dict[str, int]:
    patterns = {
        "absolute_paths": re.compile(r"/(?:home|tmp|mnt|root|workspace)/", re.I),
        "credentials": re.compile(r"(?:github_pat_|ghp_|sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,})"),
    }
    result = Counter()
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl", ".csv", ".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        result["control_characters"] += sum(
            ord(char) < 32 and char not in "\t\n\r" for char in text
        )
        for name, pattern in patterns.items():
            result[name] += len(pattern.findall(text))
    return dict(result)


def _jsonl_count(path: Path) -> int:
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL: {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"JSONL record is not an object: {path}:{line_number}")
            count += 1
    return count


def _write_readmes(root: Path, counts: dict[str, Any], include_media: bool) -> None:
    dataset_license = Path(__file__).resolve().parents[3] / "DATA_LICENSE"
    for destination in (root, root / "public_candidate", root / "restricted_candidate"):
        shutil.copyfile(dataset_license, destination / "LICENSE")
    media_note = "copied to the restricted candidate" if include_media else "not copied"
    (root / "README.md").write_text(
        f"""# Sci-MMR 235-task release candidate

This local staging directory follows the frozen benchmark described in
[arXiv:2609.11243](https://arxiv.org/abs/2609.11243). It contains
{counts['samples']} tasks from {counts['articles']} source papers.

`public_candidate/benchmark.jsonl` contains blind questions and source
metadata. `restricted_candidate/benchmark.jsonl` contains the gold answers and
structured annotations. Source-media files are {media_note}; all media and
source licenses remain subject to individual review.

The release contains benchmark records and annotations. Model responses,
tool-call logs, scores, experiment summaries, construction-batch records,
and internal review materials are excluded from both upload folders.

Original Sci-MMR records and annotations use CC BY 4.0. Source-paper figures,
tables, and captions retain their original rights notices. See `LICENSE`.
""",
        encoding="utf-8",
    )
    (root / "public_candidate" / "README.md").write_text(
        """---
pretty_name: Sci-MMR 235-task benchmark
license: cc-by-4.0
configs:
- config_name: default
  data_files:
  - split: benchmark
    path: benchmark.jsonl
---

# Sci-MMR public candidate

`benchmark.jsonl` is the blind `benchmark` split. It contains stable task IDs,
questions, taxonomy, response requirements, captions, and source identifiers;
gold answers and image pixels are omitted. The `metadata/` directory contains
the auxiliary reference and source manifests.

Original Sci-MMR records and annotations are licensed under CC BY 4.0.
Third-party materials retain their original copyright, attribution, license,
and permission notices. See `LICENSE` for the scope of the dataset license.

## Citation

```bibtex
@misc{li2026scimmr,
  title = {Sci-MMR: Benchmarking Multi-Step Evidence-Grounded Scientific Reasoning in Multimodal Agents},
  author = {Jiaqiang Li and others},
  year = {2026},
  eprint = {2609.11243},
  archivePrefix = {arXiv}
}
```
""",
        encoding="utf-8",
    )
    (root / "restricted_candidate" / "README.md").write_text(
        """---
pretty_name: Sci-MMR annotations
license: cc-by-4.0
configs:
- config_name: default
  data_files:
  - split: benchmark
    path: benchmark.jsonl
---

# Sci-MMR annotations

This candidate includes gold answers, witness graphs, evidence/claim
annotations, and optional source-paper images. The original Sci-MMR records
and annotations use CC BY 4.0. Third-party materials retain their source
licenses, attribution, and permission notices; see `LICENSE`.

`qa/` contains task-local `multihop_qa_output.json` files accepted by the
construction, inference, and evaluation commands. With cleared reference
images available, pass `qa/` as the inference input directory. These are
dataset annotations; model outputs and scores are not part of this package.
""",
        encoding="utf-8",
    )
    (root / "DATA_DICTIONARY.md").write_text(
        """# Release field dictionary

`public_candidate/benchmark.jsonl` exposes `id`, source identifiers, the four
taxonomy fields, `difficulty_band`, `question`, `response_requirements`,
`reference_ids`, and nested reference metadata. The restricted record adds
`gold_answer`, `reasoning_outline`, and `focal_claim_id`.

Graph, evidence, claim, established-basis, and reasoning-step
records are separate JSONL files under
`restricted_candidate/metadata/`.
The `qa/` directory provides the same annotated tasks in the pipeline's
`multihop_qa_output.json` format with relative media paths.
""",
        encoding="utf-8",
    )
    (root / "UPLOAD.md").write_text(
        """# Upload sequence

## 1. Create the repository

On Hugging Face, choose **New → Dataset** and create a repository such as
`sci-mmr`. Keep the repository private while the release checklist is being
reviewed.

## 2. Authenticate locally

Create a User Access Token with **Write** permission at
`https://huggingface.co/settings/tokens`, then log in on the machine running
the upload. The interactive form avoids putting the token in shell history:

```bash
python -m pip install -U huggingface_hub
hf auth login
hf auth whoami
```

Alternatively, set `HF_TOKEN` in the current shell and run
`hf auth login --token "$HF_TOKEN"`; unset it after the upload.

## 3. Upload the public candidate

Run from the directory containing this staging folder:

```bash
hf upload <username>/<dataset-name> --repo-type=dataset public_candidate .
```

The card config maps `benchmark.jsonl` to the `benchmark` split. Check the
Dataset Viewer and load it with `datasets` after upload:

```python
from datasets import load_dataset
dataset = load_dataset("<username>/<dataset-name>", split="benchmark")
print(dataset)
```

Upload `restricted_candidate` to a separate private or gated dataset only
after gold-answer disclosure and source-media rights decisions are complete.
The GitHub token is unrelated; use a separate Hugging Face token and never
commit it.
""",
        encoding="utf-8",
    )


def export(input_zip: Path, output_dir: Path, *, include_media: bool, overwrite: bool) -> dict[str, Any]:
    input_zip = input_zip.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not input_zip.is_file():
        raise FileNotFoundError(input_zip)
    if output_dir == input_zip.parent or output_dir in input_zip.parents:
        raise ValueError("output directory must not contain the input archive")
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"output directory exists: {output_dir}")
        if not output_dir.is_dir():
            raise NotADirectoryError(output_dir)
        if not (output_dir / "release_manifest.json").is_file():
            raise ValueError("existing output is not a generated release candidate")
        backup = output_dir.with_name(
            output_dir.name + ".backup-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        )
        shutil.move(str(output_dir), str(backup))
    output_dir.mkdir(parents=True)

    stats: Counter[str] = Counter()
    affected_tasks: set[str] = set()
    with zipfile.ZipFile(input_zip) as archive:
        raw = {name: _read_csv(archive, relative) for name, relative in TABLES.items()}
        samples = [_clean_row(row, stats, affected_tasks) for row in raw["samples"]]
        tables = {
            name: [_clean_row(row, stats, affected_tasks) for row in rows]
            for name, rows in raw.items()
            if name not in {"samples", "media_manifest"}
        }
        media_manifest = [_clean_row(row, stats, affected_tasks) for row in raw["media_manifest"]]
        graphs = _clean_graphs(archive, stats, affected_tasks)
        sources = _source_manifest(samples)
        _assign_release_ids(samples, tables, graphs, sources)
        references = _reference_rows(tables["references"], public=False, include_media=include_media)
        public_references = _reference_rows(tables["references"], public=True, include_media=False)
        public_tasks = _tasks(samples, public_references, restricted=False)
        restricted_tasks = _tasks(samples, references, restricted=True)

        public_root = output_dir / "public_candidate"
        restricted_root = output_dir / "restricted_candidate"
        _write_jsonl(public_root / "benchmark.jsonl", public_tasks)
        _write_jsonl(public_root / "metadata/references.jsonl", public_references)
        _write_jsonl(public_root / "metadata/source_manifest.jsonl", sources)
        _write_jsonl(restricted_root / "metadata/source_manifest.jsonl", sources)
        _write_jsonl(
            public_root / "metadata/media_manifest.jsonl",
            [
                {
                    "media_id": row.get("media_id", ""),
                    "media_path": None,
                    "image_width": row.get("image_width", ""),
                    "image_height": row.get("image_height", ""),
                    "image_format": row.get("image_format", ""),
                    "image_bytes": row.get("image_bytes", ""),
                    "reference_use_count": row.get("reference_use_count", ""),
                    "sample_count": row.get("sample_count", ""),
                    "media_release_status": "review_required",
                }
                for row in media_manifest
            ],
        )

        _write_jsonl(restricted_root / "benchmark.jsonl", restricted_tasks)
        _write_jsonl(restricted_root / "metadata/references.jsonl", references)
        _write_jsonl(restricted_root / "metadata/graphs.jsonl", (_release_record(graph) for graph in graphs))
        _write_pipeline_qa(restricted_root, restricted_tasks, graphs, tables["reasoning_steps"])
        for name, rows in tables.items():
            if name == "references":
                continue
            _write_jsonl(restricted_root / f"metadata/{name}.jsonl", (_release_record(row) for row in rows))
        _write_jsonl(
            restricted_root / "metadata/media_manifest.jsonl",
            [
                {
                    **{key: value for key, value in row.items() if key != "sha256"},
                    "media_path": row.get("media_path") if include_media else None,
                    "media_available": bool(include_media),
                    "media_release_status": "review_required",
                }
                for row in media_manifest
            ],
        )
        copied_media = _copy_media(archive, restricted_root / "media") if include_media else 0

    review_rows = []
    for row in tables["evidence_nodes"]:
        status = str(row.get("visual_support_status") or "")
        visual_text = str(row.get("visual_evidence_text") or "")
        if not visual_text or status == "unsupported":
            review_rows.append(
                {
                    "task_id": row.get("key", ""),
                    "evidence_id": row.get("evidence_id", ""),
                    "visual_support_status": status,
                    "review_reason": "missing_visual_text" if not visual_text else "unsupported_visual_support",
                    "label": row.get("label", ""),
                }
            )
    _write_jsonl(output_dir / "quarantine/evidence_review.jsonl", review_rows)
    _write_jsonl(
        output_dir / "quarantine/text_review.jsonl",
        [
            {"task_id": task_id, "review_reason": "notation_or_control_character_review"}
            for task_id in sorted(affected_tasks)
        ],
    )

    _write_csv(
        output_dir / "rights_review.csv",
        [
            "article_group_id",
            "discipline",
            "article_id",
            "source_url",
            "identifier_type",
            "license",
            "permission_or_redistribution_basis",
            "media_status",
            "reviewer",
            "review_notes",
        ],
        [
            {
                **row,
                "license": "",
                "permission_or_redistribution_basis": "",
                "media_status": "review_required",
                "reviewer": "",
                "review_notes": "",
            }
            for row in sources
        ],
    )

    counts: dict[str, Any] = {
        "samples": len(samples),
        "articles": len({row["article_group_id"] for row in samples}),
        "references": len(tables["references"]),
        "evidence_nodes": len(tables["evidence_nodes"]),
        "claim_nodes": len(tables["claim_nodes"]),
        "established_basis_nodes": len(tables["established_basis_nodes"]),
        "reasoning_steps": len(tables["reasoning_steps"]),
        "graphs": len(graphs),
        "media": len(media_manifest),
        "copied_media": copied_media,
        "difficulty": dict(Counter(row["difficulty_band"] for row in samples)),
        "disciplines": dict(Counter(row["discipline"] for row in samples)),
        "manual_subfigure_total": sum(int(row["manual_subfigure_count"]) for row in tables["references"]),
    }
    _write_readmes(output_dir, counts, include_media)
    scan = _scan_text(output_dir)
    jsonl_counts = {
        str(path.relative_to(output_dir)): _jsonl_count(path)
        for path in output_dir.rglob("*.jsonl")
    }
    sample_ids = {row["key"] for row in samples}
    graph_ids = {str(row.get("key") or "") for row in graphs}
    reference_ids = {str(row.get("task_id") or "") for row in references}
    media_paths = {
        str(row.get("media_path") or "")
        for row in references
        if row.get("media_path")
    }
    media_paths_safe = all(
        not Path(path).is_absolute() and ".." not in Path(path).parts
        for path in media_paths
    )
    media_files_exist = all(
        (restricted_root / path).is_file() for path in media_paths
    ) if include_media else not media_paths
    validation = {
        "schema": "sci_mmr_hf_release_candidate_v1",
        "source_snapshot": input_zip.name,
        "status": "review_required",
        "ready_for_public_upload": False,
        "ready_for_restricted_upload": False,
        "counts": counts,
        "expected_counts": EXPECTED,
        "jsonl_record_counts": jsonl_counts,
        "checks": {
            "counts_match_snapshot": all(counts.get(key) == value for key, value in EXPECTED.items()),
            "public_task_keys_unique": len({row["id"] for row in public_tasks}) == len(samples),
            "restricted_task_keys_unique": len({row["id"] for row in restricted_tasks}) == len(samples),
            "public_nested_fields_are_typed": all(
                isinstance(row["response_requirements"], dict)
                and isinstance(row["reference_ids"], list)
                and isinstance(row["references"], list)
                for row in public_tasks
            ),
            "graph_keys_match_tasks": graph_ids == sample_ids,
            "reference_keys_match_tasks": reference_ids == sample_ids,
            "pipeline_qa_count_matches_tasks": len(list((restricted_root / "qa").glob("*/*/multihop_qa_output.json"))) == len(samples),
            "public_has_no_gold_answer": all("gold_answer" not in row for row in public_tasks),
            "dataset_only_metadata": all(
                path.stem in {
                    "references", "graphs", "evidence_nodes", "claim_nodes",
                    "established_basis_nodes", "reasoning_steps", "media_manifest", "source_manifest",
                }
                for path in (restricted_root / "metadata").glob("*.jsonl")
            ),
            "public_has_no_media_pixels": not (public_root / "media").exists(),
            "copied_media_matches_manifest": copied_media == (len(media_manifest) if include_media else 0),
            "media_paths_safe": media_paths_safe,
            "media_paths_resolve": media_files_exist,
            "metadata_has_no_absolute_paths": scan["absolute_paths"] == 0,
            "metadata_has_no_credentials": scan["credentials"] == 0,
            "metadata_has_no_control_characters": scan["control_characters"] == 0,
            "public_questions_have_no_replacement_markers": not any(
                "\ufffd" in json.dumps(row, ensure_ascii=False) for row in public_tasks
            ),
        },
        "quality_flags": {
            "affected_text_tasks": len(affected_tasks),
            "unresolved_control_characters": stats["unresolved_control_characters"],
            "normalized_unicode_sequences": stats["normalized_unicode_sequences"],
            "evidence_review_rows": len(review_rows),
            "source_licenses_pending": len(sources),
            "media_rights_pending": len(media_manifest),
            "metadata_scan": scan,
        },
    }
    (output_dir / "validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "release_manifest.json").write_text(
        json.dumps(
            {
                "schema": "sci_mmr_release_manifest_v1",
                "dataset_name": "Sci-MMR",
                "benchmark_version": "bench_v2_235",
                "split": "benchmark",
                "dataset_license": "cc-by-4.0",
                "third_party_materials": "source_terms_apply",
                "source_snapshot": input_zip.name,
                "counts": counts,
                "public_candidate": "public_candidate",
                "restricted_candidate": "restricted_candidate",
                "rights_review": "rights_review.csv",
                "validation": "validation.json",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return validation


def main() -> int:
    args = _args()
    validation = export(
        args.input_zip,
        args.output_dir,
        include_media=args.include_media,
        overwrite=args.overwrite,
    )
    print(json.dumps(validation["counts"], ensure_ascii=False, sort_keys=True))
    print(json.dumps(validation["quality_flags"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
