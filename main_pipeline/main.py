
from dotenv import load_dotenv
from dataclasses import dataclass
from typing import Callable
import argparse
import os
import re

import verify as verify_module
import tptp as tptp_module
from main_pipeline.clients import make_client, OpenAILLMClient
from main_pipeline.arithmetic import check_operations
from main_pipeline.gsm8k_prompts import GSM8K_FOL_TEMPLATE

load_dotenv()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_QUESTION = '''\
There are 87 oranges and 290 bananas in Philip's collection. If the bananas are organized into 2 groups and oranges are organized into 93 groups.
How big is each group of bananas?
'''

# ─── Prompt Templates ─────────────────────────────────────────────────────────

COT_PROMPT = '''\
I will give you a question. Provide a logical argument for the answer. Explain every step of your logical reasoning in the format of a logical syllogism where each premise follows from the previous one, with enough context where I can understand your logic even without the full story. 

End your response with The answer is: X where X is your final answer. X should just be a number, with no units, no formatting, and no trailing explanation. So your formatting 
should be:
EXPLANATION
The answer is: X

Here is the question:

{question}
'''

STRUCTURED_FOL_TEMPLATE = '''\
Convert the following chain-of-thought reasoning into structured first-order logic (FOL).

IMPORTANT: You must faithfully represent the EXACT reasoning steps in the chain of thought below — do not add new inferences, skip steps, or alter the logic. Every inference must correspond directly to a step in the original reasoning.

=== SYNTAX ===
- Quantifiers: ∀ (universal), ∃ (existential)
- Connectives: ∧ (and), ∨ (or), → (implies), ¬ (not)
- Predicates: CamelCase (e.g., InRoom, Holding, FoundDead, MurderLocation)
- Constants: lowercase with underscores (e.g., alice, bob, mr_black, kitchen)
- Variables: single lowercase letters (x, y, z, w, t) — only in quantified formulas

=== VOCABULARY ===
Before writing any formulas, read the whole reasoning and CHOOSE and FIX the vocabulary you will use. The vocabulary is:
- the predicates, each written with its arity and a one-line description of what it means
- the constants, covering every proper noun, entity, and number the reasoning refers to

Keep it small: AT MOST 5 predicates. Choose them so that they cover every step of the reasoning before you start,
rather than inventing new symbols as you go. The four built-in arithmetic predicates below (Sum, Difference,
Product, Quotient) are always available, do not count toward the limit, and must NOT be declared.

Output the fixed vocabulary as the first section (## VOCABULARY). Once fixed, it cannot change: every FACT, OP, RULE,
and INFERENCE below must be built ONLY from these predicates, the built-in arithmetic predicates, and these constants.
If a step seems to need a symbol you did not fix, go back and choose a better vocabulary instead of adding one.

=== BUILT-IN ARITHMETIC PREDICATES ===
The last argument is always the result:
- Sum(a, b, ..., r)       — a + b + ... = r   (two or more addends)
- Difference(a, b, r)     — a − b = r
- Product(a, b, ..., r)   — a × b × ... = r   (two or more factors)
- Quotient(a, b, r)       — a ÷ b = r
Arguments are plain numbers: no units, no $, no %, no thousands separators. Write percentages as decimals
(20% of 50 → Product(0.2, 50, 10)).

=== OUTPUT CATEGORIES ===
After the vocabulary, produce exactly four more sections. Each one must be expressed entirely in the fixed vocabulary:

## FACTS
Ground atomic formulas taken directly from the question. No quantifiers.
Each fact is one atomic predicate applied to constants.
A fact may only contain numbers that appear in the question (or direct restatements of them, such as
"a dozen" → 12). Never put a computed value or an arithmetic relationship in a fact.

## OPERATIONS
Every arithmetic calculation the reasoning performs, one calculation per line, each a single built-in
arithmetic predicate applied to numbers. Copy the operands and the result EXACTLY as the reasoning states them,
even if the result looks wrong — do NOT correct the arithmetic; these lines are checked separately.
Break multi-step calculations into one line per step (204 + 160 + 330 = 694 → Sum(204, 160, 330, 694);
(3 × 12) − 5 = 31 → Product(3, 12, 36) then Difference(36, 5, 31)).

## RULES
Universally quantified formulas — usually implications, but also disjunctions when the reasoning appeals to an
exhaustive case split — that encode external, linguistic, or basic mathematical knowledge.
Every rule MUST start with ∀. These are general principles, not story-specific.
If they include ground atomic formulas, those formulas must be defined as facts or operations.
When a rule involves arithmetic, it must refer to a built-in arithmetic predicate as a condition rather than
computing anything itself, e.g. ∀x∀n∀m∀p (Boxes(x,n) ∧ PerBox(x,m) ∧ Product(n,m,p) → Total(x,p)).

## INFERENCES
Derived conclusions. Each inference MUST cite the FACT/OP/RULE/INF labels it depends on
and name the inference rule used (Modus Ponens, Universal Instantiation, etc.).

=== OUTPUT FORMAT ===
Each line follows this format:
LABEL: <natural language gloss> :: <FOL formula>

Use :: as the delimiter between the gloss and the formula.
Labels are FACT-1, FACT-2, ..., OP-1, OP-2, ..., RULE-1, RULE-2, ..., INF-1, INF-2, ...

=== CONSTRAINTS ===
- ONLY use syntax described in the vocabulary and syntax sections. Must follow the fixed vocabulary.
- Every predicate and constant that appears in a formula MUST be declared in ## VOCABULARY
  (except the built-in arithmetic predicates).
- No mathematical operation may appear under ## FACTS. Every calculation goes under ## OPERATIONS.
- Do NOT merge a fact and a rule into one formula.
- Every inference MUST cite its premises by label.
- Output ONLY the vocabulary section and the four labeled sections. If the reasoning performs no
  arithmetic, keep the ## OPERATIONS header and leave it empty. No extra explanation.

=== EXAMPLE 1 (logic) ===
HERE IS EXAMPLE COT REASONING:
Bonnie is a student who attends the school. Anyone who chaperones high school dances is not a student who attends
the school, so Bonnie does not chaperone high school dances. Every person who is an inactive and disinterested
member of their community chaperones high school dances, so Bonnie is not an inactive and disinterested member of
her community. Every person either performs in school talent shows often or is an inactive and disinterested member
of their community, so Bonnie performs in school talent shows often. Anyone who performs in school talent shows
often attends and is very engaged with school events. So Bonnie attends and is very engaged with school events.

CORRECT OUTPUT LOOKS LIKE THIS:

## VOCABULARY
Predicates:
Students(x) — x is a student who attends the school
Chaperone(x) — x chaperones high school dances
Inactive(x) — x is an inactive and disinterested member of their community
TalentShows(x) — x performs in school talent shows often
Engaged(x) — x attends and is very engaged with school events
Constants:
bonnie

## FACTS
FACT-1: Bonnie is a student who attends the school :: Students(bonnie)

## OPERATIONS

## RULES
RULE-1: Anyone who chaperones high school dances is not a student who attends the school :: ∀x (Chaperone(x) → ¬Students(x))
RULE-2: Every inactive and disinterested member of their community chaperones high school dances :: ∀x (Inactive(x) → Chaperone(x))
RULE-3: Every person either performs in school talent shows often or is an inactive and disinterested member of their community :: ∀x (TalentShows(x) ∨ Inactive(x))
RULE-4: Anyone who performs in school talent shows often attends and is very engaged with school events :: ∀x (TalentShows(x) → Engaged(x))

## INFERENCES
INF-1: Bonnie does not chaperone high school dances, from FACT-1 and RULE-1 by Modus Tollens :: ¬Chaperone(bonnie)
INF-2: Bonnie is not an inactive and disinterested member of her community, from INF-1 and RULE-2 by Modus Tollens :: ¬Inactive(bonnie)
INF-3: Bonnie performs in school talent shows often, from INF-2 and RULE-3 by Disjunctive Syllogism :: TalentShows(bonnie)
INF-4: Bonnie attends and is very engaged with school events, from INF-3 and RULE-4 by Modus Ponens :: Engaged(bonnie)

=== EXAMPLE 2 (arithmetic) ===
HERE IS EXAMPLE COT REASONING:
Sam buys 3 boxes of pencils with 12 pencils in each box. 3 boxes times 12 pencils per box is 36 pencils, so Sam
has 36 pencils. He gives away 5 pencils. 36 minus 5 is 31, so Sam has 31 pencils left.

CORRECT OUTPUT LOOKS LIKE THIS:

## VOCABULARY
Predicates:
Boxes(x, n) — x bought n boxes of pencils
PerBox(x, n) — each of x's boxes holds n pencils
GaveAway(x, n) — x gave away n pencils
Has(x, n) — x has n pencils
Constants:
sam, 3, 12, 5, 36, 31

## FACTS
FACT-1: Sam buys 3 boxes of pencils :: Boxes(sam, 3)
FACT-2: Each box holds 12 pencils :: PerBox(sam, 12)
FACT-3: Sam gives away 5 pencils :: GaveAway(sam, 5)

## OPERATIONS
OP-1: 3 times 12 is 36 :: Product(3, 12, 36)
OP-2: 36 minus 5 is 31 :: Difference(36, 5, 31)

## RULES
RULE-1: If x bought n boxes of m pencils each and n × m = p, then x has p pencils :: ∀x∀n∀m∀p (Boxes(x,n) ∧ PerBox(x,m) ∧ Product(n,m,p) → Has(x,p))
RULE-2: If x has n pencils, gives away k, and n − k = r, then x has r pencils left :: ∀x∀n∀k∀r (Has(x,n) ∧ GaveAway(x,k) ∧ Difference(n,k,r) → Has(x,r))

## INFERENCES
INF-1: Sam has 36 pencils, from FACT-1, FACT-2, OP-1, and RULE-1 by Universal Instantiation and Modus Ponens :: Has(sam, 36)
INF-2: Sam has 31 pencils left, from INF-1, FACT-3, OP-2, and RULE-2 by Universal Instantiation and Modus Ponens :: Has(sam, 31)

=== CHAIN OF THOUGHT REASONING TO CONVERT ===
{cot_text}
'''

COT_REPAIR_TEMPLATE = '''\
The following chain-of-thought reasoning has logical errors identified during verification.
Your job is to produce corrected chain-of-thought reasoning that fixes all the reported issues.

=== ORIGINAL QUESTION ===
{question}

=== ORIGINAL CHAIN OF THOUGHT REASONING ===
{cot_text}

=== ERROR REPORT ===
{error_report}

=== INSTRUCTIONS ===
Revise the chain-of-thought reasoning to fix the errors identified above. Ensure:
- Every fact you state is directly supported by the question.
- Every rule or principle you apply is sound and correctly used.
- Your reasoning steps are logically valid.

Use the same output format as before:
EXPLANATION
The answer is: X
'''

FOL_REPAIR_TEMPLATE = '''\
The following structured first-order logic (FOL) extraction has errors.
Your job is to fix all the reported errors and produce a corrected version. 

IMPORTANT: Your repairs must stay faithful to the EXACT reasoning steps in the original chain of thought — do not add new inferences, skip steps, or alter the logic. Only fix what the error report identifies.

=== ORIGINAL CHAIN OF THOUGHT REASONING ===
{cot_text}

=== CURRENT STRUCTURED FOL (with errors) ===
{structured_fol}

=== ERROR REPORT ===
{error_report}

=== INSTRUCTIONS ===
Fix the issues identified in the error report. Ensure:
- Every FACT is directly supported by or obviously entailed from the story, and contains no calculation.
- Every calculation is an OP line using Sum, Difference, Product, or Quotient, with the result copied from the
  reasoning.
- Every RULE is a sound commonsense or logical principle.
- Every INFERENCE correctly follows from its cited premises.
- All TPTP syntax issues are corrected.
- Every predicate and constant used is declared in ## VOCABULARY. Keep the original fixed vocabulary unless an error
  requires changing it; if you do change it, re-fix the whole vocabulary and rewrite every formula to match.

Use the same output format as before:
LABEL: <natural language gloss> :: <FOL formula>

Output ONLY the five sections (## VOCABULARY, ## FACTS, ## OPERATIONS, ## RULES, ## INFERENCES). No extra explanation.
'''


# ─── Utilities ────────────────────────────────────────────────────────────────

def extract_answer(text: str) -> str:
    """Extract the last number from model output."""
    num_matches = re.findall(r'[$€£]?\d[\d,]*\.?\d*', text)
    if num_matches:
        return num_matches[-1]
    return ""


def _write(path: str, content: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(content)


# ─── Task ─────────────────────────────────────────────────────────────────────

@dataclass
class Task:
    """The benchmark-specific pieces of the pipeline: prompts, answer extraction, and the
    fact/rule check. The loop in run_pipeline is the same for every task."""
    cot_prompt: str
    fol_template: str
    cot_repair_template: str
    fol_repair_template: str
    extract_answer: Callable[[str], str]
    verify_fol: Callable  # (question, structured_fol, client=...) -> (has_errors, report)


MATH_TASK = Task(
    cot_prompt=COT_PROMPT,
    fol_template=GSM8K_FOL_TEMPLATE,
    cot_repair_template=COT_REPAIR_TEMPLATE,
    fol_repair_template=FOL_REPAIR_TEMPLATE,
    extract_answer=extract_answer,
    verify_fol=verify_module.verify_fol,
)


# ─── Plain Prompt (no CoT / FOL) ──────────────────────────────────────────────

def run_plain(question: str, output_dir: str = None, reasoning_client=None) -> dict:
    """
    Ask the model directly — no chain-of-thought, no FOL scaffolding.
    Saves intermediates to output_dir if provided.
    Returns: {answer, response_text}
    """
    if reasoning_client is None:
        reasoning_client = OpenAILLMClient()
    prompt = (
        "Answer the following question. End your answer with 'The answer is: X' "
        f"where X is your final answer.\n\n{question}"
    )
    response_text = reasoning_client.complete(prompt)
    answer = extract_answer(response_text)

    if output_dir:
        _write(os.path.join(output_dir, "plain_prompt.txt"), prompt)
        _write(os.path.join(output_dir, "plain_response.txt"), response_text)
        _write(os.path.join(output_dir, "plain_answer.txt"), answer)

    return {"answer": answer, "response_text": response_text}


# ─── Full Pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(question: str, max_retries: int = 5, output_dir: str = None,
                 reasoning_client=None, verifier_client=None, task: Task = None,
                 formal=None) -> dict:
    """
    Run the full CoT → Structured FOL → Verify → TPTP pipeline with error-feedback retries.
    Saves all intermediate outputs to output_dir if provided.
    `task` supplies the prompts, answer extraction, and fact/rule check (default: MATH_TASK).
    `formal` is an optional DSPy FormalVerifier / RetraceVerifier whose extract/convert replace
    the FOL and TPTP prompts (the fact/rule check still uses task.verify_fol).

    Returns:
        answer          — extracted final answer string
        cot_text        — full chain-of-thought reasoning
        structured_fol  — final (post-repair) structured FOL
        tptp_text       — final TPTP output
        attempts        — number of retry attempts used
        passed_verify   — whether the last FOL passed verification
        passed_tptp     — whether the last TPTP passed prover checks
        verify_reports  — list of verify reports (one per attempt)
        tptp_reports    — list of tptp reports (one per attempt that reached tptp)
    """
    if reasoning_client is None:
        reasoning_client = OpenAILLMClient()
    if verifier_client is None:
        verifier_client = OpenAILLMClient()
    if task is None:
        task = MATH_TASK

    def extract_fol(cot: str) -> str:
        return formal.extract(cot) if formal is not None else verifier_client.complete(
            task.fol_template.format(cot_text=cot))

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        _write(os.path.join(output_dir, "question.txt"), question)

    # ── Stage 1: Chain-of-Thought ──────────────────────────────────────────────
    print("=== Stage 1: Chain-of-Thought Reasoning ===")
    cot_text = reasoning_client.complete(task.cot_prompt.format(question=question))
    print(cot_text)

    if output_dir:
        _write(os.path.join(output_dir, "cot.txt"), cot_text)

    # ── Stage 2: Initial FOL Extraction ───────────────────────────────────────
    print("\n=== Stage 2: Initial FOL Extraction ===")
    structured_fol = extract_fol(cot_text)
    print(structured_fol)

    verify_reports = []
    tptp_reports = []
    passed_verify = False
    passed_tptp = False
    tptp_text = ""
    attempts_used = 0

    for attempt in range(1, max_retries + 1):
        attempts_used = attempt
        print(f"\n--- Pipeline Attempt {attempt} of {max_retries} ---")

        if output_dir:
            _write(
                os.path.join(output_dir, f"fol_attempt_{attempt}.txt"),
                structured_fol,
            )

        # ── verify.py ─────────────────────────────────────────────────────────
        print("\n[verify] Checking fact grounding and rule plausibility...")
        verify_errors, verify_report = task.verify_fol(question, structured_fol, client=verifier_client)
        verify_reports.append(verify_report)
        print(verify_report)

        print("\n[arithmetic] Checking operations with the theorem prover...")
        arith_errors, arith_report, _ = check_operations(structured_fol)
        print(arith_report)

        if output_dir:
            _write(
                os.path.join(output_dir, f"verify_attempt_{attempt}.txt"),
                verify_report,
            )
            _write(
                os.path.join(output_dir, f"arithmetic_attempt_{attempt}.txt"),
                arith_report,
            )

        if verify_errors or arith_errors:
            print(f"\n[verify] Reasoning errors found. Asking reasoning client to produce new CoT...")
            cot_text = reasoning_client.complete(task.cot_repair_template.format(
                question=question,
                cot_text=cot_text,
                error_report=f"{verify_report}\n\n{arith_report}",
            ))
            print("\n[repair] Updated CoT:")
            print(cot_text)
            print("\n[repair] Re-extracting FOL from updated CoT...")
            structured_fol = extract_fol(cot_text)
            print(structured_fol)
            if output_dir:
                _write(os.path.join(output_dir, f"cot_repair_attempt_{attempt}.txt"), cot_text)
            continue  # re-verify on next attempt

        passed_verify = True

        # ── tptp.py ───────────────────────────────────────────────────────────
        print("\n[tptp] Converting FOL to TPTP and running prover...")
        if formal is not None:
            tptp_text = formal.convert(structured_fol)
            tptp_result = tptp_module.check_tptp(tptp_text)
            tptp_errors, tptp_report = tptp_result["has_errors"], tptp_result["report"]
        else:
            tptp_text, tptp_errors, tptp_report = tptp_module.convert_and_check(
                structured_fol, client=verifier_client)
        tptp_reports.append(tptp_report)
        print("\n[tptp] TPTP output:")
        print(tptp_text)
        print("\n[tptp] Prover report:")
        print(tptp_report)

        if output_dir:
            _write(
                os.path.join(output_dir, f"tptp_attempt_{attempt}.tptp"),
                tptp_text,
            )
            _write(
                os.path.join(output_dir, f"tptp_report_attempt_{attempt}.txt"),
                tptp_report,
            )

        if tptp_errors:
            print(f"\n[tptp] Errors found. Asking LLM to repair...")
            if formal is not None:
                # Re-extract from the CoT with the optimized prompts rather than the FOL repair
                # prompt (which is not part of the DSPy program).
                structured_fol = extract_fol(cot_text)
            else:
                structured_fol = verifier_client.complete(task.fol_repair_template.format(
                    cot_text=cot_text,
                    structured_fol=structured_fol,
                    error_report=f"TPTP/Prover errors:\n{tptp_report}",
                ))
            print("\n[repair] Updated FOL:")
            print(structured_fol)
            passed_verify = False  # must re-verify after repair
            continue

        passed_tptp = True
        print("\n=== All checks passed! ===")
        break

    else:
        print(f"\n[warning] Max retries ({max_retries}) reached. Using best available FOL.")

    # ── Save final outputs ────────────────────────────────────────────────────
    if output_dir:
        _write(os.path.join(output_dir, "fol_final.txt"), structured_fol)
        _write(os.path.join(output_dir, "tptp_final.tptp"), tptp_text)
        if verify_reports:
            _write(os.path.join(output_dir, "verify_final.txt"), verify_reports[-1])

    # Also write to SCRIPT_DIR for verify.py / tptp.py standalone compatibility
    with open(os.path.join(SCRIPT_DIR, "story.txt"), "w") as f:
        f.write(question)
    with open(os.path.join(SCRIPT_DIR, "structured_fol.txt"), "w") as f:
        f.write(structured_fol)
    with open(os.path.join(SCRIPT_DIR, "output.tptp"), "w") as f:
        f.write(tptp_text)

    if attempts_used >= max_retries and not (passed_verify and passed_tptp):
        answer = "could not verify the answer"
    else:
        answer = task.extract_answer(cot_text)
    if output_dir:
        _write(os.path.join(output_dir, "pipeline_answer.txt"), answer)

    print(f"\n=== Final Answer ===")
    print(f"The answer is: {answer}")

    return {
        "answer": answer,
        "cot_text": cot_text,
        "structured_fol": structured_fol,
        "tptp_text": tptp_text,
        "attempts": attempts_used,
        "passed_verify": passed_verify,
        "passed_tptp": passed_tptp,
        "verify_reports": verify_reports,
        "tptp_reports": tptp_reports,
    }


# ─── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the CoT → FOL → Verify → TPTP pipeline.",
    )
    parser.add_argument(
        "--question", "-q",
        default=DEFAULT_QUESTION,
        help="The question to answer (defaults to the built-in example).",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default=None,
        help="Directory to write intermediate files (cot.txt, fol_attempt_N.txt, etc.).",
    )
    parser.add_argument(
        "--max-retries", "-r",
        type=int,
        default=5,
        help="Max verify/tptp repair attempts (default: 5).",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Run plain prompt only (no CoT/FOL pipeline).",
    )
    parser.add_argument(
        "--client", "-c",
        choices=["openai", "kimi", "deepseek"],
        default="openai",
        help="Reasoning client to use for CoT/FOL generation (default: openai). "
             "Verification always uses openai.",
    )
    args = parser.parse_args()

    reasoning_client = make_client(args.client)
    verifier_client = OpenAILLMClient()

    if args.plain:
        result = run_plain(args.question, output_dir=args.output_dir, reasoning_client=reasoning_client)
        print(f"Answer: {result['answer']}")
    else:
        run_pipeline(
            args.question,
            max_retries=args.max_retries,
            output_dir=args.output_dir,
            reasoning_client=reasoning_client,
            verifier_client=verifier_client,
        )
