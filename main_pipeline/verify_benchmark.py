"""
Verify-only benchmark: generate CoT, verify it (fact/rule + TPTP), flag as incorrect if
verification fails. No repair loop. Measures how well verification catches wrong answers
vs. incorrectly rejecting right ones.

A flagged item means the pipeline could not verify the CoT, i.e. it marks that answer
incorrect. An item that passes verification is marked correct.

Stats reported:
  - Incorrect marked incorrect: CoT was wrong AND verification could not verify it
  - Correct marked correct:     CoT was right AND verification verified it
  - Incorrect marked correct:   CoT was wrong BUT verification verified it (missed error)
  - Correct marked incorrect:   CoT was right BUT verification could not verify it

Usage:
    python verify_benchmark.py
    python verify_benchmark.py --dataset data/dataset.json
    python verify_benchmark.py --num-problems 20 --client kimi
    python verify_benchmark.py --output-dir ./my_run --skip-tptp
"""

import argparse
import json
import os
from datetime import datetime

from main_pipeline.main import MATH_TASK
from main_pipeline.tptp import check_tptp, convert_and_check
from main_pipeline.clients import (
    make_client, OpenAILLMClient,
    start_cost_log, set_cost_context, call_log_mark, summarize_costs, print_cost_summary,
)
from main_pipeline.benchmark import answers_match
from main_pipeline.derivation_tree import build_derivation_tree
from main_pipeline.arithmetic import check_operations

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _write(path: str, content: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(content)


# ─── Single-item runner ────────────────────────────────────────────────────────

def run_verify_only(
    question: str,
    output_dir: str = None,
    reasoning_client=None,
    verifier_client=None,
    skip_tptp: bool = False,
    formal=None,
    task=None,
    cot_text: str = None,
) -> dict:
    """
    Generate CoT, convert to FOL, run verification once (no repair).
    `formal` is an optional formal_dspy FormalVerifier whose (optimized) prompts replace
    the FOL extraction and TPTP conversion prompts.
    `task` supplies the prompts, answer extraction, and fact/rule check (default: MATH_TASK).
    `cot_text` verifies an existing reasoning trace instead of generating one.

    Returns:
        cot_text          — raw CoT output
        cot_answer        — answer extracted from CoT
        structured_fol    — FOL extracted from CoT
        verify_flagged    — True if verify.py, the arithmetic check, OR tptp found errors
        verify_report     — text report from verify.py
        arithmetic_report — text report from the arithmetic check of OPERATIONS
        tptp_report       — text report from tptp (empty string if skipped or not reached)
        passed_verify     — whether fact/rule check passed
        passed_arithmetic — whether every OPERATION was proved correct
        passed_tptp       — whether TPTP check passed (None if skipped)
    """
    if reasoning_client is None:
        reasoning_client = OpenAILLMClient()
    if verifier_client is None:
        verifier_client = OpenAILLMClient()
    if task is None:
        task = MATH_TASK

    # Stage 1: CoT
    if cot_text is None:
        cot_text = reasoning_client.complete(task.cot_prompt.format(question=question))
    cot_answer = task.extract_answer(cot_text)

    if output_dir:
        _write(os.path.join(output_dir, "question.txt"), question)
        _write(os.path.join(output_dir, "cot.txt"), cot_text)

    # Stage 2: FOL extraction
    if formal is not None:
        structured_fol = formal.extract(cot_text)
    else:
        structured_fol = verifier_client.complete(task.fol_template.format(cot_text=cot_text))

    if output_dir:
        _write(os.path.join(output_dir, "fol.txt"), structured_fol)

    # Stage 3: fact/rule verification
    verify_errors, verify_report = task.verify_fol(question, structured_fol, client=verifier_client)

    # Stage 4: arithmetic check of OPERATIONS (theorem prover, no LLM)
    arith_errors, arith_report, arith_tptp = check_operations(structured_fol)

    if output_dir:
        _write(os.path.join(output_dir, "verify_report.txt"), verify_report)
        _write(os.path.join(output_dir, "arithmetic_report.txt"), arith_report)
        if arith_tptp:
            _write(os.path.join(output_dir, "arithmetic.tptp"), arith_tptp)

    base = {
        "cot_text": cot_text,
        "cot_answer": cot_answer,
        "structured_fol": structured_fol,
        "verify_report": verify_report,
        "arithmetic_report": arith_report,
        "passed_verify": not verify_errors,
        "passed_arithmetic": not arith_errors,
    }

    if verify_errors or arith_errors:
        return {
            **base,
            "verify_flagged": True,
            "tptp_report": "",
            "passed_tptp": None if skip_tptp else False,
        }

    # Stage 5: TPTP (optional)
    if skip_tptp:
        return {
            **base,
            "verify_flagged": False,
            "tptp_report": "",
            "passed_tptp": None,
        }

    if formal is not None:
        tptp_text = formal.convert(structured_fol)
        tptp_result = check_tptp(tptp_text)
        tptp_errors, tptp_report = tptp_result["has_errors"], tptp_result["report"]
    else:
        tptp_text, tptp_errors, tptp_report = convert_and_check(structured_fol, client=verifier_client)

    if output_dir:
        _write(os.path.join(output_dir, "tptp.tptp"), tptp_text)
        _write(os.path.join(output_dir, "tptp_report.txt"), tptp_report)

    return {
        **base,
        "verify_flagged": tptp_errors,
        "tptp_report": tptp_report,
        "passed_tptp": not tptp_errors,
    }


# ─── Benchmark runner ──────────────────────────────────────────────────────────

def run_verify_benchmark(
    dataset_path: str,
    output_dir: str,
    num_problems: int = None,
    reasoning_client=None,
    verifier_client=None,
    skip_tptp: bool = False,
    reasoning_client_name: str = "openai",
    verifier_client_name: str = "claude",
    formal=None,
    task=None,
) -> dict:
    with open(dataset_path) as f:
        dataset = json.load(f)

    items = dataset["items"]
    if num_problems is not None:
        items = items[:num_problems]
    total = len(items)

    if reasoning_client is None:
        reasoning_client = OpenAILLMClient()
    if verifier_client is None:
        verifier_client = OpenAILLMClient()

    # Counters
    cot_correct_count = 0
    flagged_count = 0
    failed_verify_count = 0
    failed_arithmetic_count = 0
    failed_tptp_count = 0
    incorrect_marked_incorrect = 0  # CoT wrong + flagged      (true positive)
    correct_marked_incorrect = 0    # CoT right + flagged      (false positive)
    incorrect_marked_correct = 0    # CoT wrong + not flagged  (false negative)
    correct_marked_correct = 0      # CoT right + not flagged  (true negative)

    results = []
    error_count = 0
    run_mark = call_log_mark()
    start_cost_log(os.path.join(output_dir, "api_calls.jsonl"))

    print(f"=== Verify-Only Benchmark: {dataset.get('name', dataset_path)} ===")
    print(f"Items: {total} | Skip TPTP: {skip_tptp}")
    print(f"CoT agent: {reasoning_client_name} | Verifier: {verifier_client_name}")
    print(f"Outputs: {output_dir}\n")
    print(f"{'ID':<12} {'Expected':<12} {'CoT Ans':<12} {'CoT OK':<10} {'Marked':<12} {'Judged'}")
    print("-" * 74)

    for item in items:
        item_id = item["id"]
        question = item["question"]
        expected = item["answer"]
        item_dir = os.path.join(output_dir, item_id)

        print(f"\n[{item_id}] Running verify-only pipeline...")
        set_cost_context(item_id=item_id)
        item_mark = call_log_mark()
        try:
            result = run_verify_only(
                question,
                output_dir=item_dir,
                reasoning_client=reasoning_client,
                verifier_client=verifier_client,
                skip_tptp=skip_tptp,
                formal=formal,
                task=task,
            )
        except Exception as e:
            item_cost = summarize_costs(item_mark)
            error_count += 1
            print(f"\n{item_id:<12} ERROR: {e}")
            results.append({
                "id": item_id,
                "question": question,
                "expected": expected,
                "outcome": "ERROR",
                "error": repr(e),
                "cost": item_cost,
            })
            continue
        item_cost = summarize_costs(item_mark)

        cot_answer = result["cot_answer"]
        flagged = result["verify_flagged"]
        cot_ok = answers_match(cot_answer, expected)

        if cot_ok:
            cot_correct_count += 1
        if flagged:
            flagged_count += 1
        if not result["passed_verify"]:
            failed_verify_count += 1
        if not result["passed_arithmetic"]:
            failed_arithmetic_count += 1
        if result["passed_verify"] and result["passed_arithmetic"] and result["passed_tptp"] is False:
            failed_tptp_count += 1

        # Flagged means "could not verify the answer", i.e. the pipeline marks it incorrect.
        marked = "incorrect" if flagged else "correct"
        pipeline_answer = "could not verify the answer" if flagged else cot_answer
        judged_ok = flagged != cot_ok

        if not cot_ok and flagged:
            incorrect_marked_incorrect += 1
            outcome = "TP"
        elif cot_ok and flagged:
            correct_marked_incorrect += 1
            outcome = "FP"
        elif not cot_ok and not flagged:
            incorrect_marked_correct += 1
            outcome = "FN"
        else:
            correct_marked_correct += 1
            outcome = "TN"

        derivation_tree = build_derivation_tree(
            result["structured_fol"],
            result["verify_report"],
            result["tptp_report"],
            result["arithmetic_report"],
        )
        if item_dir:
            _write(
                os.path.join(item_dir, "derivation_tree.json"),
                json.dumps(derivation_tree, indent=2),
            )

        entry = {
            "id": item_id,
            "question": question,
            "expected": expected,
            "cot_answer": cot_answer,
            "cot_correct": cot_ok,
            "verify_flagged": flagged,
            "pipeline_answer": pipeline_answer,
            "marked": marked,
            "judged_correctly": judged_ok,
            "passed_verify": result["passed_verify"],
            "passed_arithmetic": result["passed_arithmetic"],
            "passed_tptp": result["passed_tptp"],
            "outcome": outcome,
            "cost": item_cost,
            "derivation_tree": derivation_tree,
        }
        results.append(entry)

        cot_marker = "✓" if cot_ok else "✗"
        judged_marker = "✓" if judged_ok else "✗"
        print(
            f"\n{item_id:<12} {expected:<12} {cot_answer:<12} {cot_marker:<10} {marked:<12} {judged_marker}"
            f"  (${item_cost['total_cost_usd']:.4f})"
        )

    set_cost_context()
    run_cost = summarize_costs(run_mark)

    # ── Aggregate stats ────────────────────────────────────────────────────────
    # `scored` excludes items that errored out (e.g. a refused/unparseable LM response)
    # before verification ran; `total` stays the count of items attempted.
    scored = total - error_count
    cot_errors = scored - cot_correct_count
    judged_correct = incorrect_marked_incorrect + correct_marked_correct
    marked_incorrect = incorrect_marked_incorrect + correct_marked_incorrect
    precision = incorrect_marked_incorrect / marked_incorrect if marked_incorrect else 0
    recall = incorrect_marked_incorrect / cot_errors if cot_errors else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    def pct(n, d):
        return f"{n/d:.1%}" if d else "n/a"

    summary = {
        "dataset": dataset.get("name", dataset_path),
        "run_id": os.path.basename(output_dir),
        "total": total,
        "errors": error_count,
        "scored": scored,
        "skip_tptp": skip_tptp,
        "reasoning_client": reasoning_client_name,
        "verifier_client": verifier_client_name,
        "reasoning_model": reasoning_client.model,
        "verifier_model": verifier_client.model,
        "cot": {
            "correct": cot_correct_count,
            "incorrect": cot_errors,
            "accuracy": round(cot_correct_count / scored, 4) if scored else 0,
        },
        "verification": {
            "marked_incorrect": flagged_count,
            "marked_correct": scored - flagged_count,
            "failed_fact_rule_check": failed_verify_count,
            "failed_arithmetic_check": failed_arithmetic_count,
            "failed_tptp_check": failed_tptp_count,
        },
        "judgment": {
            "incorrect_marked_incorrect": incorrect_marked_incorrect,
            "correct_marked_correct": correct_marked_correct,
            "incorrect_marked_correct": incorrect_marked_correct,
            "correct_marked_incorrect": correct_marked_incorrect,
            "judged_correct": judged_correct,
            "accuracy": round(judged_correct / scored, 4) if scored else 0,
        },
        "error_detection": {
            "true_positives": incorrect_marked_incorrect,
            "false_positives": correct_marked_incorrect,
            "false_negatives": incorrect_marked_correct,
            "true_negatives": correct_marked_correct,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        },
        "cost": run_cost,
    }

    misjudged = [r for r in results if r.get("outcome") != "ERROR" and not r["judged_correctly"]]

    print("\n" + "=" * 74)
    print(f"{'RESULTS SUMMARY':^74}")
    print("=" * 74)
    print(f"  Total items                : {total}")
    if error_count:
        print(f"  Errored (skipped)          : {error_count}/{total}  ({pct(error_count, total)})")
    print(f"  CoT correct                : {cot_correct_count}/{scored}  ({pct(cot_correct_count, scored)})")
    print(f"  CoT incorrect              : {cot_errors}/{scored}  ({pct(cot_errors, scored)})")
    print()
    print(f"  -- Verification Judgment --")
    print(f"  Incorrect marked incorrect : {incorrect_marked_incorrect}/{cot_errors}  ({pct(incorrect_marked_incorrect, cot_errors)} of wrong answers caught)")
    print(f"  Correct marked correct     : {correct_marked_correct}/{cot_correct_count}  ({pct(correct_marked_correct, cot_correct_count)} of right answers verified)")
    print(f"  Incorrect marked correct   : {incorrect_marked_correct}/{cot_errors}  ({pct(incorrect_marked_correct, cot_errors)} of wrong answers missed)")
    print(f"  Correct marked incorrect   : {correct_marked_incorrect}/{cot_correct_count}  ({pct(correct_marked_incorrect, cot_correct_count)} of right answers rejected)")
    print(f"  Judged correctly           : {judged_correct}/{scored}  ({pct(judged_correct, scored)})")
    print()
    print(f"  -- Detection Metrics --")
    print(f"  Precision                  : {precision:.1%}")
    print(f"  Recall                     : {recall:.1%}")
    print(f"  F1                         : {f1:.4f}")
    print()

    if misjudged:
        print(f"  -- Misjudged Items --")
        for r in misjudged:
            print(f"    {r['id']}")
            print(f"      expected      : {r['expected']!r}")
            print(f"      cot answer    : {r['cot_answer']!r}")
            print(f"      pipeline says : {r['pipeline_answer']!r}")
        print()

    print(f"  -- Verification Internals --")
    print(f"  Marked incorrect           : {flagged_count}/{scored}  ({pct(flagged_count, scored)})")
    print(f"  Marked correct             : {scored - flagged_count}/{scored}  ({pct(scored - flagged_count, scored)})")
    print(f"  Failed fact/rule check     : {failed_verify_count}/{scored}  ({pct(failed_verify_count, scored)})")
    print(f"  Failed arithmetic check    : {failed_arithmetic_count}/{scored}  ({pct(failed_arithmetic_count, scored)})")
    print(f"  Failed TPTP check          : {failed_tptp_count}/{scored}  ({pct(failed_tptp_count, scored)})")
    print()
    print_cost_summary(run_cost)
    print("=" * 74)

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nWrote {os.path.join(output_dir, 'summary.json')}")
    print(f"Wrote {os.path.join(output_dir, 'results.json')}")

    return summary


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Verify-only benchmark: flag CoT answers using verification, measure detection quality.",
    )
    parser.add_argument(
        "--dataset", "-d",
        default=os.path.join(SCRIPT_DIR, "..", "data", "dataset.json"),
        help="Path to dataset JSON (default: data/dataset.json).",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default=None,
        help="Root output directory. A timestamped sub-folder is created automatically.",
    )
    parser.add_argument(
        "--num-problems", "-n",
        type=int,
        default=None,
        help="Number of problems to run (default: all).",
    )
    parser.add_argument(
        "--client", "-c",
        choices=["openai", "claude", "kimi", "deepseek", "vllm", "bedrock"],
        default="openai",
        help="Reasoning client for CoT generation (default: openai).",
    )
    parser.add_argument(
        "--verifier",
        choices=["openai", "claude", "kimi", "deepseek", "vllm", "bedrock"],
        default="claude",
        help="Verification client for FOL extraction and fact/rule checking (default: claude / opus).",
    )
    parser.add_argument(
        "--skip-tptp",
        action="store_true",
        help="Skip the TPTP/prover step and only use fact/rule verification.",
    )
    parser.add_argument(
        "--formal-program",
        default=None,
        help="program.json from formal_dspy.optimize; its prompts replace FOL extraction and TPTP conversion.",
    )
    args = parser.parse_args()

    reasoning_client = make_client(args.client)
    verifier_client = make_client(args.verifier)

    formal = None
    if args.formal_program:
        from formal_dspy.lm import make_lm
        from formal_dspy.program import FormalVerifier
        formal = FormalVerifier()
        formal.load(args.formal_program)
        formal.set_lm(make_lm(args.verifier))

    run_id = datetime.now().strftime("verify_run_%Y%m%d_%H%M%S")
    base_dir = args.output_dir or os.path.join(SCRIPT_DIR, "..", "benchmark_outputs")
    output_dir = os.path.join(base_dir, run_id)

    run_verify_benchmark(
        dataset_path=args.dataset,
        output_dir=output_dir,
        num_problems=args.num_problems,
        reasoning_client=reasoning_client,
        verifier_client=verifier_client,
        skip_tptp=args.skip_tptp,
        reasoning_client_name=args.client,
        verifier_client_name=args.verifier,
        formal=formal,
    )
