"""
Run the verify-only pipeline on ReTraceQA's human-annotated reasoning traces.

Per item: the verifier client formalizes the given small-model trace (no CoT is generated), the fact/rule
check and TPTP prover check run once (verify_benchmark.run_verify_only with RETRACEQA_TASK), and the
result is compared with the human annotation. The trace is flawed if annotators marked a first wrong
paragraph; the pipeline's predicted first error is the earliest paragraph among its flagged lines.

Metrics:
  - detection: flagged vs. flawed (precision, recall, F1), with recall by error class and on traces that
    reach the right answer despite the flaw (process errors)
  - the paper's step-level metric (Table 3): "correct" = correct traces left unflagged, "error" = flawed
    traces whose predicted first error is the annotated paragraph, F1 = their harmonic mean

Usage:
    python -m main_pipeline.retraceqa_benchmark -n 20 --verifier bedrock
    python -m main_pipeline.retraceqa_benchmark --subsets strategyqa --flawed-only -n 50
    # Fresh eval on traces never used in DSPy train/val/test (~2109 available):
    python -m main_pipeline.retraceqa_benchmark --split held-out -n 200 --verifier bedrock \
        --program formal_dspy/runs/retraceqa_20261202_213333/program.json
    # Re-score the optimize run's held-out test split (150 traces):
    python -m main_pipeline.retraceqa_benchmark --split optimize-test --verifier bedrock \
        --program formal_dspy/runs/retraceqa_20261202_213333/program.json

Output: benchmark_outputs/retraceqa_run_<timestamp>/
    summary.json, results.json, and per item: question.txt, cot.txt, fol.txt, verify_report.txt,
    tptp_report.txt, derivation_tree.json
"""

import argparse
import json
import os
import random
import re
import sys
from dataclasses import replace
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main_pipeline.clients import (
    make_client, start_cost_log, set_cost_context, call_log_mark, summarize_costs, print_cost_summary,
)
from main_pipeline.derivation_tree import build_derivation_tree
from main_pipeline.retraceqa import (
    ANSWER_EXTRACTION_PROMPT, ERROR_CLASSES, RETRACEQA_TASK, SUBSETS, load_retraceqa, predicted_first_error,
)
from main_pipeline.verify_benchmark import run_verify_only

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.join(SCRIPT_DIR, "..")
DEFAULT_OPTIMIZE_REPORT = os.path.join(
    REPO_ROOT, "formal_dspy", "runs", "retraceqa_20261202_213333", "report.json")
DEFAULT_PROGRAM = os.path.join(
    REPO_ROOT, "formal_dspy", "runs", "retraceqa_20261202_213333", "program.json")
CLIENTS = ["openai", "claude", "kimi", "deepseek", "vllm", "bedrock"]


def load_optimize_splits(report_path: str) -> dict[str, set[str]]:
    with open(report_path) as f:
        report = json.load(f)
    return {name: set(ids) for name, ids in report["splits"].items()}


def select_items(items, split: str, splits: dict[str, set[str]] | None, num_problems, start, seed,
                 balanced: bool):
    """Filter by DSPy split, then shuffle (optionally round-robin across subsets)."""
    if split == "held-out":
        used = splits["train"] | splits["val"] | splits["test"]
        items = [it for it in items if it["id"] not in used]
    elif split == "optimize-test":
        items = [it for it in items if it["id"] in splits["test"]]
    elif split == "optimize-train":
        items = [it for it in items if it["id"] in splits["train"]]
    elif split != "all":
        raise ValueError(f"Unknown split {split!r}")

    rng = random.Random(seed)
    if balanced and num_problems is not None:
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

    items = list(items)
    rng.shuffle(items)
    items = items[start:]
    return items[:num_problems] if num_problems is not None else items


def _write(path: str, content: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(content)


def _ratio(n, d):
    return round(n / d, 4) if d else None


def extract_trace_answer(item, client) -> str:
    reply = client.complete(ANSWER_EXTRACTION_PROMPT.format(question=item["question"], trace=item["trace"]))
    if item["answer"] in ("yes", "no"):
        m = re.search(r"\b(yes|no)\b", reply, re.I)
        return m.group(1).lower() if m else "none"
    m = re.search(r"\b([A-H])\b", reply)
    return m.group(1) if m else "none"


def judge_question(item, reference: bool) -> str:
    """The question shown to the fact/rule judge; with `reference`, also the gold answer and dataset facts."""
    if not reference:
        return item["question"]
    text = f"{item['question']}\nCorrect answer: {item['answer']}"
    if item["facts"]:
        text += f"\nSupporting facts: {item['facts']}"
    return text


def run_item(item, item_dir, verifier_client, skip_tptp, reference, program=None) -> dict:
    task = RETRACEQA_TASK
    if program is not None:
        task = replace(RETRACEQA_TASK, verify_fol=lambda question, fol, client=None: program.judge(question, fol))
    result = run_verify_only(judge_question(item, reference), output_dir=item_dir,
                             reasoning_client=verifier_client, verifier_client=verifier_client,
                             skip_tptp=skip_tptp, formal=program, task=task, cot_text=item["trace"])
    tree = build_derivation_tree(result["structured_fol"], result["verify_report"], result["tptp_report"],
                                 result["arithmetic_report"])
    _write(os.path.join(item_dir, "derivation_tree.json"), json.dumps(tree, indent=2))

    flagged = result["verify_flagged"]
    error_nodes = [e["node"] for e in tree["errors"]]
    predicted = predicted_first_error(flagged, tree)

    trace_answer = extract_trace_answer(item, verifier_client)
    flawed = item["first_error"] >= 0
    return {
        "id": item["id"],
        "subset": item["subset"],
        "trace_model": item["trace_model"],
        "expected": item["answer"],
        "trace_answer": trace_answer,
        "answer_correct": trace_answer == item["answer"],
        "flawed": flawed,
        "first_error": item["first_error"],
        "error_class": item["error_class"],
        "num_paragraphs": item["num_paragraphs"],
        "verify_flagged": flagged,
        "predicted_first_error": predicted,
        "step_correct": predicted == item["first_error"],
        "outcome": {(True, True): "TP", (False, True): "FP", (True, False): "FN", (False, False): "TN"}[
            (flawed, flagged)],
        "passed_verify": result["passed_verify"],
        "passed_tptp": result["passed_tptp"],
        "flagged_by": {
            "fact": any(n.startswith("FACT-") for n in error_nodes),
            "rule": any(n.startswith("RULE-") for n in error_nodes),
            "inference": any(n.startswith("INF-") for n in error_nodes),
            "unlocated": flagged and not error_nodes,
        },
        "flagged_nodes": error_nodes,
    }


def score(rows) -> dict:
    flawed = [r for r in rows if r["flawed"]]
    ok = [r for r in rows if not r["flawed"]]
    tp = sum(r["verify_flagged"] for r in flawed)
    fp = sum(r["verify_flagged"] for r in ok)
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, len(flawed))
    correct_acc = _ratio(len(ok) - fp, len(ok))
    error_acc = _ratio(sum(r["step_correct"] for r in flawed), len(flawed))

    def hmean(a, b):
        if a is None or b is None:
            return None
        return round(2 * a * b / (a + b), 4) if a + b else 0.0

    return {
        "items": len(rows),
        "flawed": len(flawed),
        "correct": len(ok),
        "detection": {
            "true_positives": tp, "false_positives": fp,
            "false_negatives": len(flawed) - tp, "true_negatives": len(ok) - fp,
            "precision": precision, "recall": recall, "f1": hmean(precision, recall),
            "accuracy": _ratio(tp + len(ok) - fp, len(rows)),
        },
        "paper_metric": {"correct": correct_acc, "error": error_acc, "f1": hmean(correct_acc, error_acc)},
    }


def summarize(results, args, verifier_client, run_cost) -> dict:
    rows = [r for r in results if r["outcome"] != "error"]
    flawed = [r for r in rows if r["flawed"]]
    flagged_flawed = [r for r in flawed if r["verify_flagged"]]

    def recall(subset):
        return f"{sum(r['verify_flagged'] for r in subset)}/{len(subset)}"

    return {
        "dataset": "ReTraceQA",
        "subsets": args.subsets,
        "total": len(results),
        "errors": len(results) - len(rows),
        "verifier_model": verifier_client.model,
        "skip_tptp": args.skip_tptp,
        "reference": args.reference,
        "overall": score(rows),
        "by_subset": {s: score([r for r in rows if r["subset"] == s]) for s in args.subsets
                      if any(r["subset"] == s for r in rows)},
        "flawed_recall_by_error_class": {c: recall([r for r in flawed if r["error_class"] == c])
                                         for c in ERROR_CLASSES},
        "flawed_recall_by_answer": {
            "right_answer (process errors)": recall([r for r in flawed if r["answer_correct"]]),
            "wrong_answer": recall([r for r in flawed if not r["answer_correct"]]),
        },
        "false_positive_rate_on_correct_traces": _ratio(sum(r["verify_flagged"] for r in rows if not r["flawed"]),
                                                       sum(not r["flawed"] for r in rows)),
        "flagged_flawed_by_stage": {k: sum(r["flagged_by"][k] for r in flagged_flawed)
                                    for k in ("fact", "rule", "inference", "unlocated")},
        "localization_on_flagged_flawed": {
            "exact": sum(r["step_correct"] for r in flagged_flawed),
            "earlier_than_annotated": sum(r["predicted_first_error"] is not None
                                          and r["predicted_first_error"] < r["first_error"] for r in flagged_flawed),
            "later_than_annotated": sum(r["predicted_first_error"] is not None
                                        and r["predicted_first_error"] > r["first_error"] for r in flagged_flawed),
            "no_paragraph": sum(r["predicted_first_error"] is None for r in flagged_flawed),
        },
        "cost": run_cost,
    }


def print_summary(summary: dict):
    o = summary["overall"]
    d, p = o["detection"], o["paper_metric"]
    print("\n" + "=" * 74)
    print(f"{'ReTraceQA RESULTS':^74}")
    print("=" * 74)
    print(f"  Items                      : {o['items']}  (flawed {o['flawed']}, correct {o['correct']}, "
          f"errors {summary['errors']})")
    print(f"  Flawed traces flagged      : {d['true_positives']}/{o['flawed']}  (recall {d['recall']})")
    print(f"  Correct traces flagged     : {d['false_positives']}/{o['correct']}  "
          f"(false positive rate {summary['false_positive_rate_on_correct_traces']})")
    print(f"  Detection                  : precision {d['precision']}  recall {d['recall']}  F1 {d['f1']}  "
          f"accuracy {d['accuracy']}")
    print(f"  Paper metric (Table 3)     : correct {p['correct']}  error {p['error']}  F1 {p['f1']}")
    print(f"  Recall by error class      : {summary['flawed_recall_by_error_class']}")
    print(f"  Recall by final answer     : {summary['flawed_recall_by_answer']}")
    print(f"  Flagged flawed, by stage   : {summary['flagged_flawed_by_stage']}")
    print(f"  Localization (flagged)     : {summary['localization_on_flagged_flawed']}")
    for s, sc in summary["by_subset"].items():
        print(f"  {s:<27}: n={sc['items']:<4} recall {sc['detection']['recall']}  "
              f"FP rate {_ratio(sc['detection']['false_positives'], sc['correct'])}  paper F1 {sc['paper_metric']['f1']}")
    print()
    print_cost_summary(summary["cost"])
    print("=" * 74)


def main():
    parser = argparse.ArgumentParser(description="ReTraceQA: verify human-annotated commonsense reasoning traces.")
    parser.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    parser.add_argument("--num-problems", "-n", type=int, default=None, help="Number of traces (default: all).")
    parser.add_argument("--start", type=int, default=0, help="Index of the first trace after shuffling (--split all).")
    parser.add_argument("--seed", type=int, default=0, help="Shuffle seed; the files are ordered by source model.")
    parser.add_argument("--balanced", action="store_true", default=True,
                        help="Round-robin across subsets when sampling with -n (default: on).")
    parser.add_argument("--no-balanced", action="store_false", dest="balanced")
    parser.add_argument("--split", choices=["all", "held-out", "optimize-test", "optimize-train"], default="held-out",
                        help="Which traces to use (default: held-out = never used in DSPy train/val/test).")
    parser.add_argument("--optimize-report", default=DEFAULT_OPTIMIZE_REPORT,
                        help="report.json with train/val/test ids from formal_dspy.optimize_retraceqa.")
    parser.add_argument("--flawed-only", action="store_true", help="Only traces annotated as containing an error.")
    parser.add_argument("--error-classes", nargs="+", choices=ERROR_CLASSES, default=None,
                        help="Only flawed traces of these error classes.")
    parser.add_argument("--verifier", choices=CLIENTS, default="bedrock",
                        help="Client for FOL extraction, fact/rule check, TPTP conversion and answer extraction.")
    parser.add_argument("--skip-tptp", action="store_true", help="Skip the TPTP prover check.")
    parser.add_argument("--reference", action="store_true",
                        help="Show the judge the gold answer and dataset facts (the paper's reference-based setting).")
    parser.add_argument("--program", default=DEFAULT_PROGRAM if os.path.exists(DEFAULT_PROGRAM) else None,
                        help="program.json from formal_dspy.optimize_retraceqa (default: the GEPA run if present).")
    parser.add_argument("--baseline", action="store_true",
                        help="Ignore --program and use the hand-written RETRACEQA_TASK prompts.")
    parser.add_argument("--output-dir", "-o", default=None,
                        help="Root output directory. A timestamped sub-folder is created automatically.")
    args = parser.parse_args()

    if os.getenv("BEDROCK_API_KEY") and not os.getenv("AWS_BEARER_TOKEN_BEDROCK"):
        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = os.environ["BEDROCK_API_KEY"]

    if args.baseline:
        args.program = None

    splits = None
    if args.split != "all":
        if not os.path.exists(args.optimize_report):
            sys.exit(f"Need --optimize-report for --split {args.split}, but missing: {args.optimize_report}")
        splits = load_optimize_splits(args.optimize_report)

    items = load_retraceqa(args.subsets)
    if args.flawed_only or args.error_classes:
        items = [it for it in items if it["first_error"] >= 0]
    if args.error_classes:
        items = [it for it in items if it["error_class"] in args.error_classes]
    items = select_items(items, args.split, splits, args.num_problems, args.start, args.seed, args.balanced)
    if not items:
        sys.exit("No traces left after filtering.")

    run_id = datetime.now().strftime("retraceqa_run_%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir or os.path.join(SCRIPT_DIR, "..", "benchmark_outputs"), run_id)
    os.makedirs(output_dir, exist_ok=True)

    verifier_client = make_client(args.verifier)
    start_cost_log(os.path.join(output_dir, "api_calls.jsonl"))
    run_mark = call_log_mark()

    program = None
    if args.program:
        from formal_dspy.lm import load_formal_program
        program = load_formal_program(args.program, args.verifier, skip_tptp=args.skip_tptp)

    by_subset = {}
    for it in items:
        by_subset[it["subset"]] = by_subset.get(it["subset"], 0) + 1
    print(f"=== ReTraceQA eval: {len(items)} traces | split={args.split} | "
          f"verifier {args.verifier} ({verifier_client.model}) | "
          f"{'reference-based' if args.reference else 'reference-free'} | "
          f"{'baseline prompts' if not args.program else f'program {args.program}'} ===")
    print(f"By subset: {by_subset}")
    print(f"Outputs: {output_dir}\n")

    results = []
    for item in items:
        item_dir = os.path.join(output_dir, item["id"])
        set_cost_context(item_id=item["id"])
        item_mark = call_log_mark()
        try:
            r = run_item(item, item_dir, verifier_client, args.skip_tptp, args.reference, program)
        except Exception as e:
            print(f"[{item['id']}] ERROR: {e}")
            r = {"id": item["id"], "subset": item["subset"], "outcome": "error", "error": str(e)}
        r["cost"] = summarize_costs(item_mark)
        results.append(r)
        if r["outcome"] != "error":
            print(f"[{r['id']}] annotated {r['first_error']:>2} ({r['error_class'] or 'correct'}) | "
                  f"{'flagged' if r['verify_flagged'] else 'verified':<8} predicted {r['predicted_first_error']} "
                  f"| answer {r['trace_answer']} vs {r['expected']}  (${r['cost']['total_cost_usd']:.4f})")
        _write(os.path.join(output_dir, "results.json"), json.dumps(results, indent=2))

    set_cost_context()
    summary = summarize(results, args, verifier_client, summarize_costs(run_mark))
    summary["split"] = args.split
    summary["program"] = args.program
    summary["optimize_report"] = args.optimize_report if args.split != "all" else None
    summary["item_ids"] = [r["id"] for r in results]
    _write(os.path.join(output_dir, "summary.json"), json.dumps(summary, indent=2))
    print_summary(summary)
    print(f"\nWrote {os.path.join(output_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
