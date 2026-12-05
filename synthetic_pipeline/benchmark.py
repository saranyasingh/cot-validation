"""
Run the FOL verify pipeline or the graph pipeline on synthetic reachability traces.

Uses the pre-written traces from generate.py (no CoT generation). Labels for detection
come from `label` (correct/incorrect); gold answers are recomputed with BFS from `facts`.

Usage:
    PYTHONPATH=. python -m synthetic_pipeline.benchmark --pipeline fol -n 20 --verifier bedrock
    PYTHONPATH=. python -m synthetic_pipeline.benchmark --pipeline graph -n 20 --verifier bedrock
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "main_pipeline"))

from main_pipeline.benchmark import answers_match
from main_pipeline.clients import (
    call_log_mark,
    make_client,
    print_cost_summary,
    set_cost_context,
    start_cost_log,
    summarize_costs,
)
from main_pipeline.folio import FOLIO_TASK, extract_answer as extract_tf_answer
from main_pipeline.verify_benchmark import run_verify_only
from synthetic_pipeline.generate import replay_answer

CLIENTS = ["openai", "claude", "kimi", "deepseek", "vllm", "bedrock"]


def _write(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(content)


def load_synthetic(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def format_question(item: dict[str, Any]) -> str:
    facts = "\n".join(f"- {e}" for e in item["facts"])
    return (
        "Given these directed connections:\n"
        f"{facts}\n\n"
        f"Question: {item['question']}\n"
        "Answer True if reachable, False otherwise."
    )


def format_cot(item: dict[str, Any]) -> str:
    claimed = bool(item["answer"])
    body = "\n".join(item["trace"])
    return f"{body}\n\nThe answer is: {'True' if claimed else 'False'}"


def gold_label(item: dict[str, Any]) -> str:
    """World-true True/False from facts + question (independent of the stored answer)."""
    return "True" if replay_answer(item["facts"], item["question"]) else "False"


def prepare_items(raw: list[dict[str, Any]], start: int, n: int | None) -> list[dict[str, Any]]:
    slice_ = raw[start:]
    if n is not None:
        slice_ = slice_[:n]
    items = []
    for row in slice_:
        gold = gold_label(row)
        claimed = "True" if row["answer"] else "False"
        items.append({
            "id": row["id"],
            "facts": row["facts"],
            "question": format_question(row),
            "raw_question": row["question"],
            "answer": gold,                 # world-true answer for answer-correctness
            "claimed_answer": claimed,      # answer asserted by the trace
            "trace": format_cot(row),
            "label": row["label"],          # correct | incorrect (trace quality)
            "error_type": row.get("error_type"),
            "flawed": row["label"] == "incorrect",
            "seed": row.get("seed"),
        })
    return items


def _detection_summary(results: list[dict]) -> dict:
    """Flagged/not-verified should catch flawed traces."""
    scored = [r for r in results if r.get("outcome") != "ERROR"]
    tp = sum(1 for r in scored if r["flawed"] and r["flagged"])
    fp = sum(1 for r in scored if not r["flawed"] and r["flagged"])
    fn = sum(1 for r in scored if r["flawed"] and not r["flagged"])
    tn = sum(1 for r in scored if not r["flawed"] and not r["flagged"])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round((tp + tn) / len(scored), 4) if scored else 0.0,
    }


def _answer_summary(results: list[dict]) -> dict:
    scored = [r for r in results if r.get("outcome") != "ERROR"]
    correct = sum(1 for r in scored if r["answer_correct"])
    return {
        "correct": correct,
        "incorrect": len(scored) - correct,
        "accuracy": round(correct / len(scored), 4) if scored else 0.0,
    }


def run_fol(
    items: list[dict[str, Any]],
    output_dir: str,
    verifier_client,
    verifier_name: str,
    skip_tptp: bool,
) -> tuple[list[dict], dict]:
    os.makedirs(output_dir, exist_ok=True)
    start_cost_log(os.path.join(output_dir, "api_calls.jsonl"))
    run_mark = call_log_mark()
    results = []

    print(f"=== Synthetic FOL verify: {len(items)} items | verifier={verifier_name} ===")
    for i, item in enumerate(items, 1):
        print(f"\n[{i}/{len(items)}] {item['id']} label={item['label']} error={item['error_type']}")
        set_cost_context(item_id=item["id"])
        item_mark = call_log_mark()
        item_dir = os.path.join(output_dir, item["id"])
        try:
            out = run_verify_only(
                item["question"],
                output_dir=item_dir,
                reasoning_client=verifier_client,  # unused when cot_text is set
                verifier_client=verifier_client,
                skip_tptp=skip_tptp,
                task=FOLIO_TASK,
                cot_text=item["trace"],
            )
            cot_answer = out["cot_answer"] or extract_tf_answer(item["trace"])
            flagged = bool(out["verify_flagged"])
            answer_correct = answers_match(cot_answer, item["answer"])
            entry = {
                "id": item["id"],
                "label": item["label"],
                "error_type": item["error_type"],
                "flawed": item["flawed"],
                "gold_answer": item["answer"],
                "claimed_answer": item["claimed_answer"],
                "cot_answer": cot_answer,
                "answer_correct": answer_correct,
                "flagged": flagged,
                "passed_verify": out["passed_verify"],
                "passed_arithmetic": out["passed_arithmetic"],
                "passed_tptp": out["passed_tptp"],
                "outcome": "OK",
                "cost": summarize_costs(item_mark),
            }
        except Exception as e:
            entry = {
                "id": item["id"],
                "label": item["label"],
                "error_type": item["error_type"],
                "flawed": item["flawed"],
                "gold_answer": item["answer"],
                "claimed_answer": item["claimed_answer"],
                "cot_answer": "",
                "answer_correct": False,
                "flagged": True,
                "outcome": "ERROR",
                "error": repr(e),
                "cost": summarize_costs(item_mark),
            }
            _write(os.path.join(item_dir, "error.txt"), repr(e))
            print(f"  ERROR: {e}")
        results.append(entry)
        _write(os.path.join(output_dir, "results.json"), json.dumps(results, indent=2))
        if entry["outcome"] != "ERROR":
            print(
                f"  gold={entry['gold_answer']} claimed={entry['claimed_answer']} "
                f"cot={entry['cot_answer']!r} flagged={entry['flagged']} "
                f"flawed={entry['flawed']}"
            )

    set_cost_context()
    detection = _detection_summary(results)
    summary = {
        "pipeline": "fol",
        "dataset": "synthetic_reachability",
        "run_id": os.path.basename(output_dir),
        "total": len(results),
        "errors": sum(1 for r in results if r.get("outcome") == "ERROR"),
        "verifier_client": verifier_name,
        "verifier_model": verifier_client.model,
        "skip_tptp": skip_tptp,
        "answer": _answer_summary(results),
        "detection": detection,
        "cost": summarize_costs(run_mark),
    }
    _print_summary(summary)
    _write(os.path.join(output_dir, "summary.json"), json.dumps(summary, indent=2))
    return results, summary


def run_graph(
    items: list[dict[str, Any]],
    output_dir: str,
    verifier_client,
    verifier_name: str,
    prover_timeout: int,
) -> tuple[list[dict], dict]:
    from graph_pipeline.benchmark import run_item
    from graph_pipeline.prove import PROVER_TIMEOUT_S
    from main_pipeline.arithmetic import find_vampire

    timeout = prover_timeout or PROVER_TIMEOUT_S
    if find_vampire() is None:
        sys.exit("Vampire not found. Set VAMPIRE_PATH or place a binary in tools/.")

    os.makedirs(output_dir, exist_ok=True)
    start_cost_log(os.path.join(output_dir, "api_calls.jsonl"))
    run_mark = call_log_mark()
    results = []

    print(f"=== Synthetic graph verify: {len(items)} items | verifier={verifier_name} ===")
    for i, item in enumerate(items, 1):
        print(f"\n[{i}/{len(items)}] {item['id']} label={item['label']} error={item['error_type']}")
        set_cost_context(item_id=item["id"])
        item_mark = call_log_mark()
        item_dir = os.path.join(output_dir, item["id"])
        try:
            out = run_item(
                {"id": item["id"], "question": item["question"], "answer": item["answer"]},
                item_dir,
                reasoning_client=verifier_client,
                verifier_client=verifier_client,
                prover_timeout=timeout,
                extract_fn=lambda cot, question="": extract_tf_answer(cot) or "",
                cot_text=item["trace"],
            )
            cot_answer = out.get("cot_answer") or extract_tf_answer(item["trace"])
            flagged = not bool(out.get("verified"))
            answer_correct = answers_match(cot_answer, item["answer"])
            entry = {
                "id": item["id"],
                "label": item["label"],
                "error_type": item["error_type"],
                "flawed": item["flawed"],
                "gold_answer": item["answer"],
                "claimed_answer": item["claimed_answer"],
                "cot_answer": cot_answer,
                "answer_correct": answer_correct,
                "flagged": flagged,
                "verified": out.get("verified"),
                "reasons": out.get("reasons") or [],
                "outcome": "OK",
                "cost": summarize_costs(item_mark),
            }
        except Exception as e:
            entry = {
                "id": item["id"],
                "label": item["label"],
                "error_type": item["error_type"],
                "flawed": item["flawed"],
                "gold_answer": item["answer"],
                "claimed_answer": item["claimed_answer"],
                "cot_answer": "",
                "answer_correct": False,
                "flagged": True,
                "outcome": "ERROR",
                "error": repr(e),
                "cost": summarize_costs(item_mark),
            }
            _write(os.path.join(item_dir, "error.txt"), repr(e))
            print(f"  ERROR: {e}")
        results.append(entry)
        _write(os.path.join(output_dir, "results.json"), json.dumps(results, indent=2, default=str))
        if entry["outcome"] != "ERROR":
            why = f" ({'; '.join(entry['reasons'])})" if entry.get("reasons") else ""
            print(
                f"  gold={entry['gold_answer']} claimed={entry['claimed_answer']} "
                f"verified={not entry['flagged']} flagged={entry['flagged']} "
                f"flawed={entry['flawed']}{why}"
            )

    set_cost_context()
    detection = _detection_summary(results)
    summary = {
        "pipeline": "graph",
        "dataset": "synthetic_reachability",
        "run_id": os.path.basename(output_dir),
        "total": len(results),
        "errors": sum(1 for r in results if r.get("outcome") == "ERROR"),
        "verifier_client": verifier_name,
        "verifier_model": verifier_client.model,
        "prover_timeout_s": timeout,
        "answer": _answer_summary(results),
        "detection": detection,
        "cost": summarize_costs(run_mark),
    }
    _print_summary(summary)
    _write(os.path.join(output_dir, "summary.json"), json.dumps(summary, indent=2))
    return results, summary


def _print_summary(summary: dict) -> None:
    d = summary["detection"]
    a = summary["answer"]
    print("\n" + "=" * 72)
    print(f"{'SYNTHETIC ' + summary['pipeline'].upper() + ' SUMMARY':^72}")
    print("=" * 72)
    print(f"  Total                      : {summary['total']}")
    print(f"  Trace answer vs gold       : {a['correct']}/{summary['total']}  ({a['accuracy']:.1%})")
    print()
    print("  -- Flawed-trace detection (flagged == catch) --")
    print(f"  TP (flawed flagged)        : {d['true_positives']}")
    print(f"  TN (clean unflagged)       : {d['true_negatives']}")
    print(f"  FP (clean flagged)         : {d['false_positives']}")
    print(f"  FN (flawed missed)         : {d['false_negatives']}")
    print(f"  Precision / recall / F1    : {d['precision']:.1%} / {d['recall']:.1%} / {d['f1']:.4f}")
    print(f"  Detection accuracy         : {d['accuracy']:.1%}")
    print()
    print_cost_summary(summary["cost"])
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify synthetic reachability traces with the FOL or graph pipeline.",
    )
    parser.add_argument(
        "--pipeline", "-p",
        choices=["fol", "graph"],
        required=True,
        help="Which verification pipeline to run.",
    )
    parser.add_argument(
        "--dataset", "-d",
        default=os.path.join(REPO_ROOT, "data", "synthetic_reachability.jsonl"),
        help="Synthetic JSONL from generate.py.",
    )
    parser.add_argument("--num-problems", "-n", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument(
        "--verifier",
        choices=CLIENTS,
        default="bedrock",
        help="Client for FOL/graph formalization (default: bedrock).",
    )
    parser.add_argument("--skip-tptp", action="store_true", help="FOL only: skip TPTP proving.")
    parser.add_argument(
        "--prover-timeout",
        type=int,
        default=20,
        help="Graph only: Vampire seconds per step (default: 20).",
    )
    parser.add_argument("--output-dir", "-o", default=None)
    args = parser.parse_args()

    raw = load_synthetic(args.dataset)
    items = prepare_items(raw, args.start, args.num_problems)
    if not items:
        sys.exit(f"No items loaded from {args.dataset}")

    if args.pipeline == "graph":
        from graph_pipeline.run import make_graph_client
        verifier_client = make_graph_client(args.verifier)
    else:
        verifier_client = make_client(args.verifier)

    run_id = datetime.now().strftime(f"synthetic_{args.pipeline}_%Y%m%d_%H%M%S")
    output_dir = os.path.join(
        args.output_dir or os.path.join(REPO_ROOT, "benchmark_outputs"),
        run_id,
    )

    if args.pipeline == "fol":
        run_fol(items, output_dir, verifier_client, args.verifier, args.skip_tptp)
    else:
        run_graph(items, output_dir, verifier_client, args.verifier, args.prover_timeout)

    print(f"\nWrote {output_dir}/summary.json and results.json")


if __name__ == "__main__":
    main()
