"""
Run the verify-only pipeline on FOLIO and score its FOL against FOLIO's annotated FOL.

Per item: the reasoning client writes a CoT ending in True / False / Uncertain, the verifier client
extracts structured FOL, the fact/rule check, arithmetic check and TPTP prover check run once
(verify_benchmark.run_verify_only with FOLIO_TASK), and then folio_score compares the extracted FOL
with the gold FOL using Vampire.

Usage:
    python -m main_pipeline.folio_benchmark -n 10
    python -m main_pipeline.folio_benchmark --client vllm --verifier bedrock -n 50
    python -m main_pipeline.folio_benchmark --labels True False --skip-tptp

Output: benchmark_outputs/folio_run_<timestamp>/
    summary.json, results.json, and per item: cot.txt, fol.txt, verify_report.txt, tptp_report.txt,
    gold_score.json, gold_score.txt
"""

import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main_pipeline.arithmetic import find_vampire
from main_pipeline.clients import (
    make_client, start_cost_log, set_cost_context, call_log_mark, summarize_costs, print_cost_summary,
)
from main_pipeline.folio import DEFAULT_DATASET, FOLIO_TASK, LABELS, load_folio
from main_pipeline.folio_score import PROVER_TIMEOUT_S, score_against_gold, score_report
from main_pipeline.verify_benchmark import run_verify_only

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CLIENTS = ["openai", "claude", "kimi", "deepseek", "vllm", "bedrock"]


def _write(path: str, content: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(content)


def _mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def _count(values):
    out = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return out


def run_item(item, item_dir, reasoning_client, verifier_client, vampire, skip_tptp, timeout) -> dict:
    result = run_verify_only(item["question"], output_dir=item_dir, reasoning_client=reasoning_client,
                             verifier_client=verifier_client, skip_tptp=skip_tptp, task=FOLIO_TASK)
    cot_answer = result["cot_answer"]
    score = score_against_gold(item, result["structured_fol"], cot_answer, verifier_client, vampire, timeout)
    _write(os.path.join(item_dir, "gold_score.json"), json.dumps(score, indent=2))
    _write(os.path.join(item_dir, "gold_score.txt"), score_report(item, score))

    cot_ok = cot_answer == item["answer"]
    flagged = result["verify_flagged"]
    return {
        "id": item["id"],
        "expected": item["answer"],
        "cot_answer": cot_answer,
        "cot_correct": cot_ok,
        "verify_flagged": flagged,
        "outcome": {(False, True): "TP", (True, True): "FP", (False, False): "FN", (True, False): "TN"}[
            (cot_ok, flagged)],
        "passed_verify": result["passed_verify"],
        "passed_tptp": result["passed_tptp"],
        "gold": {k: score.get(k) for k in ("status", "gold_label", "gold_consistent", "extracted_label",
                                           "conclusion", "recall", "soundness", "inference_truth")},
    }


def summarize(results, reasoning_client, verifier_client, run_cost) -> dict:
    total = len(results)
    scored = [r for r in results if r["gold"]["status"] == "scored"]
    consistent = [r for r in scored if r["gold"]["gold_consistent"]]
    outcomes = _count(r["outcome"] for r in results)
    errors = [r for r in results if r.get("error")]

    def label_acc(rows):
        return round(sum(r["gold"]["extracted_label"] == r["expected"] for r in rows) / len(rows), 4) if rows else None

    def gold_means(rows):
        return {
            "items": len(rows),
            "premise_recall": _mean(r["gold"]["recall"] for r in rows),
            "premise_soundness": _mean(r["gold"]["soundness"] for r in rows),
            "inference_truth": _mean(r["gold"]["inference_truth"] for r in rows),
            "extracted_label_accuracy": label_acc(rows),
            "conclusion": _count(r["gold"]["conclusion"] for r in rows if r["gold"]["conclusion"]),
        }

    return {
        "dataset": "folio-validation (v0.0)",
        "total": total,
        "errors": len(errors),
        "reasoning_model": reasoning_client.model,
        "verifier_model": verifier_client.model,
        "cot": {
            "correct": sum(r["cot_correct"] for r in results),
            "accuracy": round(sum(r["cot_correct"] for r in results) / total, 4) if total else 0,
            "by_label": {lab: f"{sum(r['cot_correct'] for r in results if r['expected'] == lab)}/"
                              f"{sum(r['expected'] == lab for r in results)}" for lab in LABELS},
        },
        "verification": {
            "true_positives": outcomes.get("TP", 0),
            "false_positives": outcomes.get("FP", 0),
            "false_negatives": outcomes.get("FN", 0),
            "true_negatives": outcomes.get("TN", 0),
        },
        "gold_scoring": {
            "status": _count(r["gold"]["status"] for r in results),
            "gold_fol_reproduces_label": f"{len(consistent)}/{len(scored)}",
            "all_scored": gold_means(scored),
            "gold_consistent_items": gold_means(consistent),
            "verified_items": gold_means([r for r in consistent if not r["verify_flagged"]]),
            "flagged_items": gold_means([r for r in consistent if r["verify_flagged"]]),
        },
        "cost": run_cost,
    }


def print_summary(summary: dict):
    c, v, g = summary["cot"], summary["verification"], summary["gold_scoring"]
    print("\n" + "=" * 74)
    print(f"{'FOLIO RESULTS':^74}")
    print("=" * 74)
    print(f"  Items                       : {summary['total']}  (errors: {summary['errors']})")
    print(f"  CoT correct                 : {c['correct']}/{summary['total']}  ({c['accuracy']:.1%})  "
          + "  ".join(f"{k} {n}" for k, n in c["by_label"].items()))
    print(f"  Verification                : wrong caught {v['true_positives']}, wrong missed {v['false_negatives']}, "
          f"right verified {v['true_negatives']}, right rejected {v['false_positives']}")
    print(f"  Gold FOL reproduces label   : {g['gold_fol_reproduces_label']}  (status {g['status']})")
    print("\n  -- Extracted FOL vs. gold FOL (items whose gold FOL reproduces its label) --")
    for name in ("gold_consistent_items", "verified_items", "flagged_items"):
        m = g[name]
        print(f"  {name:<22}: n={m['items']:<4} recall {m['premise_recall']}  soundness {m['premise_soundness']}  "
              f"INFs true {m['inference_truth']}  label from FOL {m['extracted_label_accuracy']}  "
              f"conclusion {m['conclusion']}")
    print()
    print_cost_summary(summary["cost"])
    print("=" * 74)


def main():
    parser = argparse.ArgumentParser(description="FOLIO: run the verify-only pipeline and score its FOL against gold FOL.")
    parser.add_argument("--dataset", "-d", default=DEFAULT_DATASET,
                        help="FOLIO JSONL with premises-FOL and conclusion-FOL (default: v0.0 validation, downloaded if missing).")
    parser.add_argument("--num-problems", "-n", type=int, default=None, help="Number of items (default: all 204).")
    parser.add_argument("--start", type=int, default=0, help="Index of the first item.")
    parser.add_argument("--labels", nargs="+", choices=LABELS, default=None, help="Only run items with these gold labels.")
    parser.add_argument("--client", "-c", choices=CLIENTS, default="openai", help="Reasoning client (CoT).")
    parser.add_argument("--verifier", choices=CLIENTS, default="claude",
                        help="Verifier client (FOL extraction, fact/rule check, TPTP, symbol alignment).")
    parser.add_argument("--skip-tptp", action="store_true", help="Skip the pipeline's own TPTP prover check.")
    parser.add_argument("--prover-timeout", type=int, default=PROVER_TIMEOUT_S,
                        help=f"Vampire seconds per gold-comparison check (default: {PROVER_TIMEOUT_S}).")
    parser.add_argument("--output-dir", "-o", default=None,
                        help="Root output directory. A timestamped sub-folder is created automatically.")
    args = parser.parse_args()

    vampire = find_vampire()
    if vampire is None:
        sys.exit("Vampire not found: set VAMPIRE_PATH, put vampire on PATH, or add tools/vampire.")

    if os.getenv("BEDROCK_API_KEY") and not os.getenv("AWS_BEARER_TOKEN_BEDROCK"):
        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = os.environ["BEDROCK_API_KEY"]

    items = load_folio(args.dataset, args.start, args.num_problems, args.labels)
    run_id = datetime.now().strftime("folio_run_%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir or os.path.join(SCRIPT_DIR, "..", "benchmark_outputs"), run_id)
    os.makedirs(output_dir, exist_ok=True)

    reasoning_client = make_client(args.client)
    verifier_client = make_client(args.verifier)
    start_cost_log(os.path.join(output_dir, "api_calls.jsonl"))
    run_mark = call_log_mark()

    print(f"=== FOLIO: {len(items)} items | CoT {args.client} ({reasoning_client.model}) | "
          f"verifier {args.verifier} ({verifier_client.model}) ===")
    print(f"Outputs: {output_dir}\n")

    results = []
    for item in items:
        item_dir = os.path.join(output_dir, item["id"])
        set_cost_context(item_id=item["id"])
        item_mark = call_log_mark()
        try:
            r = run_item(item, item_dir, reasoning_client, verifier_client, vampire, args.skip_tptp,
                         args.prover_timeout)
        except Exception as e:
            print(f"[{item['id']}] ERROR: {e}")
            r = {"id": item["id"], "expected": item["answer"], "cot_answer": "", "cot_correct": False,
                 "verify_flagged": True, "outcome": "error", "error": str(e),
                 "gold": {"status": "error", "conclusion": None, "recall": None, "soundness": None,
                          "inference_truth": None, "extracted_label": None, "gold_consistent": None}}
        r["cost"] = summarize_costs(item_mark)
        results.append(r)
        g = r["gold"]
        print(f"[{r['id']}] gold {r['expected']:<9} CoT {r['cot_answer'] or '-':<9} "
              f"{'flagged' if r['verify_flagged'] else 'verified':<8} | gold FOL: {g['status']}, "
              f"recall {g['recall']}, soundness {g['soundness']}, label from FOL {g['extracted_label']}, "
              f"conclusion {g['conclusion']}  (${r['cost']['total_cost_usd']:.4f})")
        _write(os.path.join(output_dir, "results.json"), json.dumps(results, indent=2))

    set_cost_context()
    summary = summarize(results, reasoning_client, verifier_client, summarize_costs(run_mark))
    _write(os.path.join(output_dir, "summary.json"), json.dumps(summary, indent=2))
    print_summary(summary)
    print(f"\nWrote {os.path.join(output_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
