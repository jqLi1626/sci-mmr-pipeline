"""Claim mixed-support auditing for argument graphs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _node_types(nodes: list[Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for n in nodes:
        if not isinstance(n, dict):
            continue
        nid = str(n.get("id") or "").strip()
        if not nid:
            continue
        out[nid] = str(n.get("type") or "").lower()
    return out


def _supported_by_edges(edges: list[Any]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for e in edges:
        if not isinstance(e, dict):
            continue
        if str(e.get("type") or "").lower() != "supported_by":
            continue
        s, t = str(e.get("source") or "").strip(), str(e.get("target") or "").strip()
        if s and t:
            pairs.append((s, t))
    return pairs


def analyze_graph(data: dict[str, Any]) -> tuple[int, int, list[str], list[str]]:
    nodes = data.get("nodes")
    edges = data.get("edges")
    if not isinstance(nodes, list):
        nodes = []
    if not isinstance(edges, list):
        edges = []

    nt = _node_types(nodes)
    sb = _supported_by_edges(edges)

    claim_supporters: dict[str, list[str]] = {}
    for s, t in sb:
        claim_supporters.setdefault(s, []).append(t)

    claim_ids = {nid for nid, ty in nt.items() if ty == "claim"}
    detail_a: list[str] = []
    count_a = 0
    for c2 in sorted(claim_ids):
        srcs = claim_supporters.get(c2, [])
        has_ev = any(nt.get(x) == "evidence" for x in srcs)
        has_claim = any(nt.get(x) == "claim" for x in srcs)
        if has_ev and has_claim:
            count_a += 1
            ev_list = [x for x in srcs if nt.get(x) == "evidence"]
            cl_list = [x for x in srcs if nt.get(x) == "claim"]
            detail_a.append(f"  claim {c2!r}: evidence={ev_list!s} claim_sources={cl_list!s}")

    detail_b: list[str] = []
    seen_b: set[tuple[str, str, str, str]] = set()
    for c1, c2 in sb:
        if nt.get(c1) != "claim" or nt.get(c2) != "claim" or c1 == c2:
            continue
        for e1 in claim_supporters.get(c1, []):
            if nt.get(e1) != "evidence":
                continue
            for e2 in claim_supporters.get(c2, []):
                if nt.get(e2) != "evidence":
                    continue
                key = (e1, c1, c2, e2)
                if key in seen_b:
                    continue
                seen_b.add(key)
                detail_b.append(f"  E1={e1!r} -> C1={c1!r} -> C2={c2!r} <- E2={e2!r}")

    return count_a, len(seen_b), detail_a, detail_b


def audit_mix_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="List argument_graph.json where a claim has both evidence and claim as supporters."
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[4] / "data" / "output",
        help="Directory containing output batches and per-article subfolders",
    )
    ap.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-claim details (mode A); with --pattern-b also print chain tuples",
    )
    ap.add_argument(
        "--pattern-b",
        action="store_true",
        help="Also compute and print the stricter chain+parallel-evidence pattern (optional)",
    )
    args = ap.parse_args(argv)
    root: Path = args.root

    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 1

    json_paths = sorted(root.rglob("argument_graph.json"))
    total = len(json_paths)
    rows: list[tuple[str, str, int, int]] = []
    errors: list[str] = []

    for p in json_paths:
        article = p.parent.name
        try:
            display_path = p.parent.relative_to(root).as_posix()
        except ValueError:
            display_path = p.parent.as_posix()
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except OSError as e:
            errors.append(f"{p}: read error: {e}")
            continue
        except json.JSONDecodeError as e:
            errors.append(f"{p}: JSON: {e}")
            continue

        if not isinstance(data, dict):
            errors.append(f"{p}: top-level is not an object")
            continue

        ca, cb, da, db = analyze_graph(data)
        rows.append((display_path, article, ca, cb))

        if args.verbose:
            if ca > 0:
                print(f"\n=== {display_path} (mode A: mixed support) ===")
                print(f"mixed_claims: {ca}")
                print("\n".join(da))
            if args.pattern_b and cb > 0:
                print(f"\n=== {display_path} (mode B: chain instances) ===")
                print(f"chain_instances: {cb}")
                print("\n".join(db))

    print("argument_graph — mode A: claim 同时被 evidence 与 claim 支持")
    print(f"root: {root.resolve()}")
    print(f"files scanned: {total}")
    n_hit = sum(1 for _, _, ca, _ in rows if ca > 0)
    print(f"files with ≥1 such claim: {n_hit}")
    print()
    print("article_path | mixed_claims")
    print("-" * 60)
    for display_path, _, ca, _ in sorted(rows, key=lambda x: (-x[2], x[0])):
        if ca > 0:
            print(f"{display_path} | {ca}")
    if n_hit == 0:
        print("(none)")

    if args.pattern_b:
        print()
        print("optional mode B — E1->C1->C2 and E2->C2 (chain_instances may be large)")
        print("article_path | chain_instances | mixed_claims")
        print("-" * 72)
        for display_path, _, ca, cb in sorted(rows, key=lambda x: (-x[3], x[0])):
            if cb > 0:
                print(f"{display_path} | {cb} | {ca}")

    if errors:
        print()
        print("Errors:")
        for line in errors:
            print(f"  {line}")

    return 0


__all__ = ["analyze_graph", "audit_mix_main"]
