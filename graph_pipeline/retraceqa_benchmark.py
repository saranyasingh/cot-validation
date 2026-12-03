"""
Evaluate the graph CoT pipeline on ReTraceQA.

Two modes:

  traces (default) — formalize each human-annotated SLM trace as an inference graph and prove
                     every step. Detection: flawed annotation vs. not verified (graph rejected).
  questions        — generate a new CoT on ReTraceQA's underlying questions (CommonsenseQA,
                     OpenBookQA, QASC, StrategyQA), then run the usual verified-vs-correct matrix.

Verified is the same three-check flag as graph_pipeline.benchmark: every step proved, no
unjustified assumptions, and a final conclusion states the CoT's answer (choice letter / yes-no).

Usage:
    PYTHONPATH=. python -m graph_pipeline.retraceqa_benchmark -n 20 --verifier bedrock
    PYTHONPATH=. python -m graph_pipeline.retraceqa_benchmark --mode questions -n 40 \\
        --client openai --verifier bedrock --subsets strategyqa
    PYTHONPATH=. python -m graph_pipeline.retraceqa_benchmark --mode traces --flawed-only -n 50

Output: benchmark_outputs/graph_retraceqa_<mode>_<timestamp>/
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from datetime import datetime

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "main_pipeline"))

from graph_pipeline.benchmark import CLIENTS, run_graph_benchmark
from graph_pipeline.prove import PROVER_TIMEOUT_S
from graph_pipeline.run import make_graph_client
from main_pipeline.retraceqa import (
    ANSWER_EXTRACTION_PROMPT,
    COT_PROMPT,
    SUBSETS,
    extract_answer,
    load_retraceqa,
    questions_for_verify,
)


def select_questions(items, num_problems, seed, balanced: bool):
    rng = random.Random(seed)
    if not balanced or num_problems is None:
        items = list(items)
        rng.shuffle(items)
        return items[:num_problems] if num_problems is not None else items

    buckets = {}
    for it in items:
        buckets.setdefault(it["subset"], []).append(it)
    for subset in buckets:
        rng.shuffle(buckets[subset])
    order, queues = [], [buckets[k] for k in sorted(buckets)]
    while any(queues) and len(order) < num_problems:
        for q in queues:
            if q and len(order) < num_problems:
                order.append(q.pop())
    return order


def select_traces(items, num_problems, seed, balanced: bool, flawed_only: bool):
    if flawed_only:
        items = [it for it in items if it["first_error"] >= 0]
    return select_questions(items, num_problems, seed, balanced)


def make_extract_fn(fallback_client):
    """Prefer explicit 'The answer is: X'; otherwise ask the verifier once."""

    def extract(cot: str, question: str = "") -> str:
        got = extract_answer(cot)
        if got:
            return got
        if not fallback_client or not question:
            return ""
        reply = fallback_client.complete(
            ANSWER_EXTRACTION_PROMPT.format(question=question, trace=cot))
        if "Choices:" not in question:
            m = re.search(r"\b(yes|no)\b", reply, re.I)
            if m:
                return m.group(1).lower()
        m = re.search(r"\b([A-H])\b", reply)
        if m:
            return m.group(1)
        m = re.search(r"\b(yes|no)\b", reply, re.I)
        return m.group(1).lower() if m else ""

    return extract


def _write(path: str, content: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(content)


def _ratio(n, d):
    return round(n / d, 4) if d else None


def add_trace_detection(results: list[dict], items_by_id: dict[str, dict]) -> dict:
    """Overlay ReTraceQA flawed-vs-not-verified detection onto graph results."""
    for r in results:
        src = items_by_id[r["id"]]
        flawed = src["first_error"] >= 0
        flagged = not r["verified"]
        r["flawed"] = flawed
        r["first_error"] = src["first_error"]
        r["error_class"] = src["error_class"]
        r["trace_model"] = src["trace_model"]
        r["num_paragraphs"] = src["num_paragraphs"]
        r["detection_outcome"] = {
            (True, True): "TP", (False, True): "FP",
            (True, False): "FN", (False, False): "TN",
        }[(flawed, flagged)]

    flawed_rows = [r for r in results if r["flawed"]]
    ok_rows = [r for r in results if not r["flawed"]]
    tp = sum(not r["verified"] for r in flawed_rows)
    fp = sum(not r["verified"] for r in ok_rows)
    fn = sum(r["verified"] for r in flawed_rows)
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, len(flawed_rows))
    f1 = None
    if precision is not None and recall is not None and precision + recall:
        f1 = round(2 * precision * recall / (precision + recall), 4)

    by_class = {}
    for cls in ("misinterpretation", "hallucination", "reasoning"):
        rows = [r for r in flawed_rows if r["error_class"] == cls]
        by_class[cls] = {
            "n": len(rows),
            "caught": sum(not r["verified"] for r in rows),
            "recall": _ratio(sum(not r["verified"] for r in rows), len(rows)),
        }

    return {
        "flawed": len(flawed_rows),
        "correct_traces": len(ok_rows),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": len(ok_rows) - fp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "correct_trace_kept": _ratio(len(ok_rows) - fp, len(ok_rows)),
        "by_error_class": by_class,
    }


def print_detection(detection: dict):
    def pct(x):
        return f"{x:.1%}" if x is not None else "n/a"

    print("\n  -- ReTraceQA detection (flawed vs. not verified) --")
    print(f"  Flawed traces              : {detection['flawed']}")
    print(f"  Correct traces             : {detection['correct_traces']}")
    print(f"  Precision / recall / F1    : "
          f"{pct(detection['precision'])} / {pct(detection['recall'])} / "
          f"{detection['f1'] if detection['f1'] is not None else 'n/a'}")
    print(f"  Correct traces kept        : {pct(detection['correct_trace_kept'])}")
    for cls, row in detection["by_error_class"].items():
        print(f"  Recall [{cls:<18}]: {row['caught']}/{row['n']}  ({pct(row['recall'])})")


def main():
    parser = argparse.ArgumentParser(
        description="Graph pipeline on ReTraceQA: verified vs. correct / flawed.")
    parser.add_argument("--mode", choices=("traces", "questions"), default="traces",
                        help="traces = annotated SLM CoTs; questions = generate new CoTs")
    parser.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    parser.add_argument("--num-problems", "-n", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--balanced", action="store_true", default=True)
    parser.add_argument("--no-balanced", action="store_false", dest="balanced")
    parser.add_argument("--flawed-only", action="store_true",
                        help="traces mode: only items with a human first-error mark")
    parser.add_argument("--client", "-c", choices=CLIENTS, default="openai",
                        help="reasoning client (questions mode); unused for traces")
    parser.add_argument("--verifier", choices=CLIENTS, default="bedrock",
                        help="graph-agent client (and answer-extraction fallback)")
    parser.add_argument("--prover-timeout", type=int, default=PROVER_TIMEOUT_S)
    parser.add_argument("--output-dir", "-o", default=None)
    args = parser.parse_args()

    if os.getenv("BEDROCK_API_KEY") and not os.getenv("AWS_BEARER_TOKEN_BEDROCK"):
        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = os.environ["BEDROCK_API_KEY"]

    reasoning_client = make_graph_client(args.client)
    verifier_client = make_graph_client(args.verifier)
    extract_fn = make_extract_fn(verifier_client)

    run_id = datetime.now().strftime(f"graph_retraceqa_{args.mode}_%Y%m%d_%H%M%S")
    output_dir = os.path.join(
        args.output_dir or os.path.join(REPO_ROOT, "benchmark_outputs"), run_id)
    os.makedirs(output_dir, exist_ok=True)

    if args.mode == "questions":
        questions = select_questions(
            questions_for_verify(args.subsets), args.num_problems, args.seed, args.balanced)
        items = [{"id": q["id"], "question": q["question"], "answer": q["answer"],
                  "subset": q["subset"]} for q in questions]
        dataset_name = f"retraceqa-questions ({', '.join(args.subsets)})"
        by_subset: dict[str, int] = {}
        for q in questions:
            by_subset[q["subset"]] = by_subset.get(q["subset"], 0) + 1
        print(f"Questions by subset: {by_subset}")
        use_existing_cot = False
        items_by_id = None
    else:
        traces = select_traces(
            load_retraceqa(args.subsets), args.num_problems, args.seed,
            args.balanced, args.flawed_only)
        items = [{
            "id": t["id"],
            "question": t["question"],
            "answer": t["answer"],
            "subset": t["subset"],
            "trace": t["trace"],
            "first_error": t["first_error"],
            "error_class": t["error_class"],
            "trace_model": t["trace_model"],
            "num_paragraphs": t["num_paragraphs"],
        } for t in traces]
        items_by_id = {t["id"]: t for t in items}
        dataset_name = f"retraceqa-traces ({', '.join(args.subsets)})"
        by_subset = {}
        for t in items:
            by_subset[t["subset"]] = by_subset.get(t["subset"], 0) + 1
        print(f"Traces by subset: {by_subset}")
        use_existing_cot = True

    results, summary = run_graph_benchmark(
        items=items,
        output_dir=output_dir,
        reasoning_client=reasoning_client,
        verifier_client=verifier_client,
        prover_timeout=args.prover_timeout,
        dataset_name=dataset_name,
        client_name=args.client,
        verifier_name=args.verifier,
        cot_prompt=COT_PROMPT,
        extract_fn=extract_fn,
        use_existing_cot=use_existing_cot,
    )

    if items_by_id is not None:
        detection = add_trace_detection(results, items_by_id)
        summary["retraceqa_detection"] = detection
        print_detection(detection)
        _write(os.path.join(output_dir, "results.json"), json.dumps(results, indent=2, default=str))

    summary["retraceqa"] = {
        "mode": args.mode,
        "subsets": args.subsets,
        "seed": args.seed,
        "balanced": args.balanced,
        "flawed_only": args.flawed_only,
        "client": args.client,
        "verifier": args.verifier,
    }
    _write(os.path.join(output_dir, "summary.json"), json.dumps(summary, indent=2))
    _write(os.path.join(output_dir, "dataset.json"), json.dumps(
        {"name": summary["dataset"], "items": [
            {k: it[k] for k in ("id", "question", "answer", "subset") if k in it}
            for it in items
        ]}, indent=2))
    print(f"\nDone: {output_dir}")


if __name__ == "__main__":
    main()
