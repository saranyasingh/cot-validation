"""
Generate a CoT on ReTraceQA's underlying questions and run the verify-only pipeline.

Questions come from CommonsenseQA, OpenBookQA, QASC and StrategyQA (the same items as in
data/retraceqa/, without the annotated SLM traces). The reasoning client writes a new CoT; the
verifier formalizes it with RETRACEQA_TASK (optionally prompts from optimize_retraceqa) and flags
errors. Scoring is the usual confusion matrix against gold answer correctness.

Usage:
    PYTHONPATH=. python -m main_pipeline.retraceqa_verify_benchmark -n 40 --client openai --verifier bedrock
    PYTHONPATH=. python -m main_pipeline.retraceqa_verify_benchmark -n 40 --subsets strategyqa qasc
    PYTHONPATH=. python -m main_pipeline.retraceqa_verify_benchmark -n 40 \
        --program formal_dspy/runs/retraceqa_20261202_213333/program.json

Output: benchmark_outputs/retraceqa_verify_run_<timestamp>/
"""

import argparse
import json
import os
import random
import sys
from dataclasses import replace
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main_pipeline.clients import make_client
from main_pipeline.retraceqa import RETRACEQA_TASK, SUBSETS, questions_for_verify
from main_pipeline.verify_benchmark import run_verify_benchmark

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CLIENTS = ["openai", "claude", "kimi", "deepseek", "vllm", "bedrock"]


def select_questions(items, num_problems, seed, balanced: bool):
    """Shuffle, optionally round-robin across subsets so a small -n is not one dataset."""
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


def main():
    parser = argparse.ArgumentParser(
        description="Generate CoTs on ReTraceQA questions and measure verifier detection quality.",
    )
    parser.add_argument("--subsets", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    parser.add_argument("--num-problems", "-n", type=int, default=None, help="Number of questions (default: all).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--balanced", action="store_true", default=True,
                        help="Round-robin across subsets when sampling (default: on).")
    parser.add_argument("--no-balanced", action="store_false", dest="balanced")
    parser.add_argument("--client", "-c", choices=CLIENTS, default="openai", help="Reasoning client (CoT).")
    parser.add_argument("--verifier", choices=CLIENTS, default="bedrock",
                        help="Verifier client (FOL, fact/rule, TPTP).")
    parser.add_argument("--skip-tptp", action="store_true")
    parser.add_argument("--program", default=None,
                        help="program.json from formal_dspy.optimize_retraceqa (FOL + judge + TPTP prompts).")
    parser.add_argument("--output-dir", "-o", default=None)
    args = parser.parse_args()

    if os.getenv("BEDROCK_API_KEY") and not os.getenv("AWS_BEARER_TOKEN_BEDROCK"):
        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = os.environ["BEDROCK_API_KEY"]

    questions = select_questions(questions_for_verify(args.subsets), args.num_problems, args.seed, args.balanced)
    run_id = datetime.now().strftime("retraceqa_verify_run_%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir or os.path.join(SCRIPT_DIR, "..", "benchmark_outputs"), run_id)
    os.makedirs(output_dir, exist_ok=True)

    dataset = {
        "name": f"retraceqa-questions ({', '.join(args.subsets)})",
        "items": [{"id": q["id"], "question": q["question"], "answer": q["answer"], "subset": q["subset"]}
                  for q in questions],
    }
    dataset_path = os.path.join(output_dir, "dataset.json")
    with open(dataset_path, "w") as f:
        json.dump(dataset, f, indent=2)

    reasoning_client = make_client(args.client)
    verifier_client = make_client(args.verifier)

    task = RETRACEQA_TASK
    formal = None
    if args.program:
        from formal_dspy.lm import make_lm
        from formal_dspy.retraceqa_program import RetraceVerifier
        formal = RetraceVerifier(skip_tptp=args.skip_tptp)
        formal.load(args.program)
        formal.set_lm(make_lm(args.verifier))
        task = replace(RETRACEQA_TASK, verify_fol=lambda question, fol, client=None: formal.judge(question, fol))

    by_subset = {}
    for q in questions:
        by_subset[q["subset"]] = by_subset.get(q["subset"], 0) + 1
    print(f"Questions by subset: {by_subset}")

    run_verify_benchmark(
        dataset_path=dataset_path,
        output_dir=output_dir,
        reasoning_client=reasoning_client,
        verifier_client=verifier_client,
        skip_tptp=args.skip_tptp,
        reasoning_client_name=args.client,
        verifier_client_name=args.verifier,
        formal=formal,
        task=task,
    )


if __name__ == "__main__":
    main()
