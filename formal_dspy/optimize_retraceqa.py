"""
GEPA-optimize the ReTraceQA verification prompts (FOL extraction, fact/rule judge, TPTP conversion)
against the human first-error annotations.

Three disjoint splits, each balanced across subsets and between correct and flawed traces:
  train  GEPA runs the program on these and reflects on the feedback to rewrite the prompts
  val    GEPA scores every candidate prompt set here and keeps the best one
  test   held out: the starting and optimized prompts are both scored here, and nowhere else
Every ReTraceQA question is unique, so no question appears in two splits.

Usage:
  python -m formal_dspy.optimize_retraceqa --auto light
  python -m formal_dspy.optimize_retraceqa --max-metric-calls 600 --num-threads 8
  python -m formal_dspy.optimize_retraceqa --eval-only                                  # baseline only
  python -m formal_dspy.optimize_retraceqa --eval-only --program formal_dspy/runs/<run>/program.json

Use the optimized prompts in the benchmark with
  python -m main_pipeline.retraceqa_benchmark --program formal_dspy/runs/<run>/program.json
"""

import argparse
import json
import os
import random
import sys
from datetime import datetime

import dspy

from formal_dspy.lm import CLIENTS, REPO_ROOT, make_lm
from formal_dspy.retraceqa_program import RetraceVerifier, feedback_metric, metric, score_prediction
from main_pipeline.clients import call_log_mark, print_cost_summary, start_cost_log, summarize_costs
from main_pipeline.retraceqa import ERROR_CLASSES, SUBSETS, load_retraceqa
from main_pipeline.retraceqa_benchmark import score
from main_pipeline.tptp import find_prover


# ─── Data ─────────────────────────────────────────────────────────────────────

def to_example(item) -> dspy.Example:
    return dspy.Example(
        question=item["question"], cot_text=item["trace"], item_id=item["id"], subset=item["subset"],
        first_error=item["first_error"], error_class=item["error_class"],
    ).with_inputs("question", "cot_text")


def balanced_splits(items, sizes: tuple[int, int, int], seed: int):
    """Train / val / test drawn round-robin from (subset, flawed) buckets, so each split is balanced."""
    buckets = {}
    for it in items:
        buckets.setdefault((it["subset"], it["first_error"] >= 0), []).append(it)
    rng = random.Random(seed)
    for key in sorted(buckets):
        rng.shuffle(buckets[key])
    order = []
    queues = [buckets[k] for k in sorted(buckets)]
    while any(queues):
        for q in queues:
            if q:
                order.append(q.pop())
    if sum(sizes) > len(order):
        sys.exit(f"Requested {sum(sizes)} traces but only {len(order)} are available.")
    n_train, n_val, n_test = sizes
    # Interleaved order puts every bucket at the front, so each slice is balanced; test is taken first
    # so that changing --train-size or --val-size never changes the test set.
    test = order[:n_test]
    val = order[n_test:n_test + n_val]
    train = order[n_test + n_val:n_test + n_val + n_train]
    return [to_example(it) for it in train], [to_example(it) for it in val], [to_example(it) for it in test]


def describe(name: str, examples) -> str:
    flawed = sum(ex.first_error >= 0 for ex in examples)
    return f"{name}: {len(examples)} traces ({len(examples) - flawed} correct, {flawed} flawed)"


# ─── Evaluation ───────────────────────────────────────────────────────────────

def summarize_eval(result) -> dict:
    rows, items = [], []
    for ex, pred, s in result.results:
        flagged = bool(getattr(pred, "flagged", True))
        predicted = getattr(pred, "predicted_first_error", None)
        rows.append({"flawed": ex.first_error >= 0, "verify_flagged": flagged,
                     "step_correct": predicted == ex.first_error, "error_class": ex.error_class})
        items.append({"id": ex.item_id, "first_error": ex.first_error, "error_class": ex.error_class,
                      "flagged": flagged, "predicted_first_error": predicted,
                      "outcome": score_prediction(ex, pred)[1], "score": s})
    flawed = [r for r in rows if r["flawed"]]
    return {
        "mean_score": round(result.score / 100, 4),
        **score(rows),
        "recall_by_error_class": {c: f"{sum(r['verify_flagged'] for r in flawed if r['error_class'] == c)}/"
                                     f"{sum(r['error_class'] == c for r in flawed)}" for c in ERROR_CLASSES},
        "items": items,
    }


def print_eval(name: str, s: dict):
    d, p = s["detection"], s["paper_metric"]
    print(f"\n  {name}: mean score {s['mean_score']:.3f}")
    print(f"    flawed flagged {d['true_positives']}/{s['flawed']}, correct flagged {d['false_positives']}/"
          f"{s['correct']}  (precision {d['precision']}, recall {d['recall']}, F1 {d['f1']})")
    print(f"    paper metric: correct {p['correct']}, error {p['error']}, F1 {p['f1']}")
    print(f"    recall by error class: {s['recall_by_error_class']}")


def evaluate(program, examples, num_threads: int) -> dict:
    evaluator = dspy.Evaluate(devset=examples, metric=metric, num_threads=num_threads,
                              display_progress=True, provide_traceback=True)
    return summarize_eval(evaluator(program))


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="GEPA-optimize the ReTraceQA verification prompts.")
    parser.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    parser.add_argument("--train-size", type=int, default=100)
    parser.add_argument("--val-size", type=int, default=60)
    parser.add_argument("--test-size", type=int, default=150)
    parser.add_argument("--verifier", choices=CLIENTS, default="bedrock",
                        help="client that runs the three prompts (default: bedrock)")
    parser.add_argument("--verifier-model", default=None, help="override the verifier client's model")
    parser.add_argument("--reflection", choices=CLIENTS, default="bedrock",
                        help="client GEPA uses to rewrite the prompts (default: bedrock)")
    parser.add_argument("--reflection-model", default=None, help="override the reflection client's model")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--auto", choices=["light", "medium", "heavy"], default=None)
    budget.add_argument("--max-metric-calls", type=int, default=None)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-tptp", action="store_true", help="optimize without the TPTP inference check")
    parser.add_argument("--eval-only", action="store_true", help="evaluate on the test split and stop")
    parser.add_argument("--program", default=None, help="start from a saved program.json")
    parser.add_argument("--output-dir", default=os.path.join(REPO_ROOT, "formal_dspy", "runs"))
    parser.add_argument("--resume", default=None, metavar="RUN_DIR",
                        help="continue an interrupted run in this retraceqa_<timestamp> folder (same other args)")
    args = parser.parse_args()
    if not args.eval_only and not (args.auto or args.max_metric_calls):
        args.auto = "light"

    if not args.skip_tptp and find_prover()[0] is None:
        sys.exit("No TPTP prover found (eprover or vampire on PATH); use --skip-tptp or install one.")

    items = load_retraceqa(args.subsets)
    train, val, test = balanced_splits(items, (args.train_size, args.val_size, args.test_size), args.seed)

    # GEPA reloads gepa/gepa_state.bin from the run folder; DSPy's response cache replays
    # calls that already finished, so the baseline evaluation is not paid for twice.
    run_dir = args.resume or os.path.join(args.output_dir, datetime.now().strftime("retraceqa_%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    start_cost_log(os.path.join(run_dir, "api_calls.jsonl"))
    mark = call_log_mark()

    task_lm = make_lm(args.verifier, args.verifier_model)
    dspy.configure(lm=task_lm)
    print("=== ReTraceQA verification prompt optimization ===")
    print(f"Verifier: {args.verifier} ({task_lm.model})  TPTP: {'off' if args.skip_tptp else 'on'}")
    for line in (describe("train", train), describe("val", val), describe("test (held out)", test)):
        print("  " + line)
    print(f"Outputs: {run_dir}")

    program = RetraceVerifier(skip_tptp=args.skip_tptp)
    if args.program:
        program.load(args.program)

    report = {"args": vars(args), "verifier_model": task_lm.model,
              "splits": {name: [ex.item_id for ex in split]
                         for name, split in (("train", train), ("val", val), ("test", test))}}

    print("\nEvaluating the starting prompts on the test split...")
    report["baseline_test"] = evaluate(program, test, args.num_threads)
    print_eval("starting prompts (test)", report["baseline_test"])

    if not args.eval_only:
        reflection_lm = make_lm(args.reflection, args.reflection_model)
        report["reflection_model"] = reflection_lm.model
        print(f"\nRunning GEPA (reflection: {args.reflection} ({reflection_lm.model}), "
              f"budget: {args.auto or f'{args.max_metric_calls} metric calls'})...")
        gepa = dspy.GEPA(metric=feedback_metric, auto=args.auto, max_metric_calls=args.max_metric_calls,
                         reflection_lm=reflection_lm, num_threads=args.num_threads, seed=args.seed,
                         track_stats=True, log_dir=os.path.join(run_dir, "gepa"))
        optimized = gepa.compile(program, trainset=train, valset=val)
        optimized.save(os.path.join(run_dir, "program.json"))
        for name, predictor in optimized.named_predictors():
            with open(os.path.join(run_dir, f"{name}_instructions.txt"), "w") as f:
                f.write(predictor.signature.instructions + "\n")
        scores = optimized.detailed_results.val_aggregate_scores
        report["val_scores"] = {"starting": scores[0], "best": max(scores), "candidates": len(scores)}
        print(f"\n  val mean score: starting prompts {scores[0]:.3f}, best candidate {max(scores):.3f} "
              f"({len(scores)} candidates)")

        print("\nEvaluating the optimized prompts on the test split...")
        report["optimized_test"] = evaluate(optimized, test, args.num_threads)
        print_eval("starting prompts (test)", report["baseline_test"])
        print_eval("optimized prompts (test)", report["optimized_test"])

    report["cost"] = summarize_costs(mark)
    with open(os.path.join(run_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)
    print()
    print_cost_summary(report["cost"])
    print(f"\nWrote {run_dir}/report.json" + ("" if args.eval_only else
          ", program.json and the optimized instructions"))


if __name__ == "__main__":
    main()
