"""
Deterministic synthetic reachability traces.

Generates seeded directed graphs, solves reachability with BFS, renders
templated English traces, and optionally injects controlled corruptions.

Labels come from construction: correct rows match BFS; incorrect rows apply
one named corruption to a correct row.

Usage:
    PYTHONPATH=. python synthetic_pipeline/generate.py --n 200 --seed 0 \\
        -o data/synthetic_reachability.jsonl
    PYTHONPATH=. python synthetic_pipeline/generate.py --self-check --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import deque
from copy import deepcopy
from typing import Any


NODE_NAMES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CORRUPTIONS = ("fake_edge", "skip_step", "flip_answer")


# ── World & solver ────────────────────────────────────────────────────────────


def generate_graph(rng: random.Random, n_nodes: int = 6, n_edges: int = 8) -> dict[str, list[str]]:
    """Seeded directed graph as adjacency lists, neighbors sorted for stability."""
    nodes = NODE_NAMES[:n_nodes]
    possible = [(a, b) for a in nodes for b in nodes if a != b]
    rng.shuffle(possible)
    edges = possible[: min(n_edges, len(possible))]
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for a, b in edges:
        adj[a].append(b)
    for n in nodes:
        adj[n] = sorted(set(adj[n]))
    return adj


def edge_facts(adj: dict[str, list[str]]) -> list[str]:
    facts = []
    for src in sorted(adj):
        for dst in adj[src]:
            facts.append(f"{src}->{dst}")
    return facts


def edge_set(adj: dict[str, list[str]]) -> set[tuple[str, str]]:
    return {(a, b) for a, bs in adj.items() for b in bs}


def bfs_path(adj: dict[str, list[str]], start: str, target: str) -> list[str] | None:
    """Shortest path from start to target, exploring neighbors in sorted order."""
    if start == target:
        return [start]
    parent: dict[str, str | None] = {start: None}
    q: deque[str] = deque([start])
    while q:
        node = q.popleft()
        for nbr in adj.get(node, []):
            if nbr in parent:
                continue
            parent[nbr] = node
            if nbr == target:
                path = [target]
                cur = target
                while parent[cur] is not None:
                    cur = parent[cur]  # type: ignore[assignment]
                    path.append(cur)
                path.reverse()
                return path
            q.append(nbr)
    return None


def reachable_nodes(adj: dict[str, list[str]], start: str) -> set[str]:
    seen = {start}
    q: deque[str] = deque([start])
    while q:
        node = q.popleft()
        for nbr in adj.get(node, []):
            if nbr not in seen:
                seen.add(nbr)
                q.append(nbr)
    return seen


def pick_query(rng: random.Random, adj: dict[str, list[str]]) -> tuple[str, str, bool, list[str] | None]:
    """Pick (start, target, answer, path). Prefer a mix of reachable / unreachable."""
    nodes = sorted(adj)
    # Try a few times to get diversity; fall back to any pair.
    for _ in range(20):
        start, target = rng.sample(nodes, 2)
        path = bfs_path(adj, start, target)
        answer = path is not None
        # Accept immediately; rng sampling already varies. Bias a bit toward
        # reachable when possible so we get path-based corruptions.
        if answer or rng.random() < 0.5:
            return start, target, answer, path
    start, target = nodes[0], nodes[-1]
    path = bfs_path(adj, start, target)
    return start, target, path is not None, path


# ── Trace rendering ───────────────────────────────────────────────────────────


def render_correct_trace(
    start: str,
    target: str,
    answer: bool,
    path: list[str] | None,
    adj: dict[str, list[str]],
) -> list[str]:
    if answer and path is not None:
        steps = []
        for a, b in zip(path, path[1:]):
            steps.append(f"{a} connects to {b}.")
        steps.append(f"Therefore {target} is reachable from {start}.")
        return steps

    # Unreachable: explore neighbors of start (and mention dead ends briefly).
    steps = []
    visited = reachable_nodes(adj, start)
    neighbors = adj.get(start, [])
    if neighbors:
        steps.append(
            f"From {start} we can reach: {', '.join(neighbors)}."
        )
    else:
        steps.append(f"{start} has no outgoing connections.")
    other = sorted(visited - {start})
    if other:
        steps.append(f"Exploring further yields: {', '.join(other)}.")
    steps.append(f"{target} never appears, so {target} is not reachable from {start}.")
    return steps


# ── Corruptions ───────────────────────────────────────────────────────────────


def corrupt_fake_edge(
    rng: random.Random,
    item: dict[str, Any],
    adj: dict[str, list[str]],
) -> dict[str, Any] | None:
    """Insert a nonexistent edge into the trace."""
    nodes = sorted(adj)
    existing = edge_set(adj)
    fake_candidates = [(a, b) for a in nodes for b in nodes if a != b and (a, b) not in existing]
    if not fake_candidates:
        return None
    a, b = rng.choice(fake_candidates)
    out = deepcopy(item)
    # Put the fake edge near the start of the reasoning.
    insert_at = 0 if not out["trace"] else min(1, len(out["trace"]) - 1)
    out["trace"] = list(out["trace"])
    out["trace"].insert(insert_at, f"{a} connects to {b}.")
    # If original answer was false, a fake path claim often pretends reachability.
    if not out["answer"]:
        out["trace"][-1] = (
            f"Therefore {out['_target']} is reachable from {out['_start']}."
        )
        out["answer"] = True
    out["label"] = "incorrect"
    out["error_type"] = "fake_edge"
    return out


def corrupt_skip_step(item: dict[str, Any]) -> dict[str, Any] | None:
    """Jump to the conclusion without intermediate hops (needs a multi-hop path)."""
    if not item["answer"]:
        return None
    # Correct reachable traces: N edge steps + 1 conclusion.
    if len(item["trace"]) < 3:
        return None
    out = deepcopy(item)
    out["trace"] = [item["trace"][0], item["trace"][-1]]
    out["label"] = "incorrect"
    out["error_type"] = "skip_step"
    return out


def corrupt_flip_answer(item: dict[str, Any]) -> dict[str, Any]:
    """Keep intermediate steps but flip the final Yes/No conclusion."""
    out = deepcopy(item)
    start, target = out["_start"], out["_target"]
    out["answer"] = not out["answer"]
    out["trace"] = list(out["trace"])
    if out["answer"]:
        out["trace"][-1] = f"Therefore {target} is reachable from {start}."
    else:
        out["trace"][-1] = f"Therefore {target} is not reachable from {start}."
    out["label"] = "incorrect"
    out["error_type"] = "flip_answer"
    return out


def apply_corruption(
    rng: random.Random,
    item: dict[str, Any],
    adj: dict[str, list[str]],
    prefer: str | None = None,
) -> dict[str, Any] | None:
    order = list(CORRUPTIONS)
    if prefer and prefer in order:
        order.remove(prefer)
        order.insert(0, prefer)
    else:
        rng.shuffle(order)

    for kind in order:
        if kind == "fake_edge":
            bad = corrupt_fake_edge(rng, item, adj)
        elif kind == "skip_step":
            bad = corrupt_skip_step(item)
        else:
            bad = corrupt_flip_answer(item)
        if bad is not None:
            return bad
    return None


# ── Item generation ───────────────────────────────────────────────────────────


def make_correct_item(
    item_id: str,
    sample_seed: int,
    rng: random.Random,
    n_nodes: int,
    n_edges: int,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    adj = generate_graph(rng, n_nodes=n_nodes, n_edges=n_edges)
    start, target, answer, path = pick_query(rng, adj)
    trace = render_correct_trace(start, target, answer, path, adj)
    item = {
        "id": item_id,
        "seed": sample_seed,
        "facts": edge_facts(adj),
        "question": f"Is {target} reachable from {start}?",
        "answer": answer,
        "trace": trace,
        "label": "correct",
        "error_type": None,
        # Internal fields stripped before write.
        "_start": start,
        "_target": target,
        "_path": path,
    }
    return item, adj


def public_fields(item: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in item.items() if not k.startswith("_")}


def generate_dataset(
    n: int,
    seed: int,
    n_nodes: int = 6,
    n_edges: int = 8,
    incorrect_frac: float = 0.5,
) -> list[dict[str, Any]]:
    """Generate n public dataset rows. Half incorrect by default."""
    master = random.Random(seed)
    rows: list[dict[str, Any]] = []
    i = 0
    attempts = 0
    max_attempts = n * 20
    while len(rows) < n and attempts < max_attempts:
        attempts += 1
        sample_seed = master.randint(0, 2**31 - 1)
        rng = random.Random(sample_seed)
        item_id = f"item_{len(rows) + 1:04d}"
        item, adj = make_correct_item(item_id, sample_seed, rng, n_nodes, n_edges)

        make_incorrect = master.random() < incorrect_frac
        if make_incorrect:
            bad = apply_corruption(rng, item, adj)
            if bad is None:
                # Could not corrupt; keep as correct or retry.
                continue
            rows.append(public_fields(bad))
        else:
            rows.append(public_fields(item))
        i += 1
    return rows


# ── Self-check ────────────────────────────────────────────────────────────────


def replay_answer(facts: list[str], question: str) -> bool:
    """Recompute reachability from facts + question (independent of stored answer)."""
    adj: dict[str, list[str]] = {}
    for fact in facts:
        a, b = fact.split("->")
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, [])
    # "Is T reachable from S?"
    parts = question.rstrip("?").split()
    # Is {target} reachable from {start}?
    target = parts[1]
    start = parts[-1]
    return bfs_path(adj, start, target) is not None


def self_check(seed: int = 0, n: int = 40) -> None:
    rows = generate_dataset(n=n, seed=seed)
    correct = [r for r in rows if r["label"] == "correct"]
    incorrect = [r for r in rows if r["label"] == "incorrect"]

    for r in correct:
        gold = replay_answer(r["facts"], r["question"])
        assert r["answer"] == gold, f"{r['id']}: correct row answer mismatch"
        # Trace conclusion should agree with answer.
        last = r["trace"][-1].lower()
        if r["answer"]:
            assert "is reachable" in last and "not reachable" not in last
        else:
            assert "not reachable" in last

    for r in incorrect:
        gold = replay_answer(r["facts"], r["question"])
        assert r["error_type"] in CORRUPTIONS, f"{r['id']}: bad error_type"
        if r["error_type"] == "flip_answer":
            assert r["answer"] != gold, f"{r['id']}: flip_answer should disagree with gold"
        elif r["error_type"] == "fake_edge":
            # Trace cites at least one edge not in facts.
            fact_edges = set(r["facts"])
            cited = []
            for step in r["trace"]:
                if " connects to " in step and not step.startswith("Therefore"):
                    a, b = step.rstrip(".").split(" connects to ")
                    cited.append(f"{a}->{b}")
            assert any(e not in fact_edges for e in cited), (
                f"{r['id']}: fake_edge should cite a nonexistent edge"
            )
        elif r["error_type"] == "skip_step":
            assert r["answer"] is True
            # Skip-step traces are short: one edge mention + conclusion.
            assert len(r["trace"]) == 2, f"{r['id']}: skip_step should drop intermediates"

    # Reproducibility
    again = generate_dataset(n=n, seed=seed)
    assert again == rows, "same seed must reproduce identical dataset"

    print(
        f"self-check passed: {len(rows)} rows "
        f"({len(correct)} correct, {len(incorrect)} incorrect), seed={seed}"
    )
    by_err: dict[str, int] = {}
    for r in incorrect:
        by_err[r["error_type"]] = by_err.get(r["error_type"], 0) + 1
    print(f"  error_types: {by_err}")


# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic synthetic reachability thought traces.",
    )
    parser.add_argument("--n", type=int, default=200, help="Number of examples (default: 200).")
    parser.add_argument("--seed", type=int, default=0, help="Master RNG seed (default: 0).")
    parser.add_argument(
        "-o", "--output",
        default="data/synthetic_reachability.jsonl",
        help="Output JSONL path (default: data/synthetic_reachability.jsonl).",
    )
    parser.add_argument("--nodes", type=int, default=6, help="Nodes per graph (default: 6).")
    parser.add_argument("--edges", type=int, default=8, help="Edges per graph (default: 8).")
    parser.add_argument(
        "--incorrect-frac",
        type=float,
        default=0.5,
        help="Fraction of incorrect examples (default: 0.5).",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run smoke checks and exit (does not write a dataset).",
    )
    args = parser.parse_args()

    if args.self_check:
        self_check(seed=args.seed, n=min(args.n, 40))
        return

    rows = generate_dataset(
        n=args.n,
        seed=args.seed,
        n_nodes=args.nodes,
        n_edges=args.edges,
        incorrect_frac=args.incorrect_frac,
    )

    # Always sanity-check before write.
    for r in rows:
        gold = replay_answer(r["facts"], r["question"])
        if r["label"] == "correct":
            assert r["answer"] == gold, f"{r['id']}: correct label but answer != BFS"
        else:
            assert r["error_type"] in CORRUPTIONS

    out_path = args.output
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    n_correct = sum(1 for r in rows if r["label"] == "correct")
    n_incorrect = len(rows) - n_correct
    print(f"Wrote {len(rows)} rows to {out_path}")
    print(f"  correct={n_correct} incorrect={n_incorrect} seed={args.seed}")


if __name__ == "__main__":
    main()
