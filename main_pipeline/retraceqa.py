"""
ReTraceQA task for the main pipeline: verify existing small-model reasoning traces on commonsense QA.

ReTraceQA (Molfese et al., 2025, arXiv:2510.09351) has 2,421 traces from 1-8B models on CommonsenseQA,
OpenBookQA, QASC and StrategyQA. Each trace is split into <paragraph_i> blocks, and annotators marked
the first wrong paragraph (-1 if every paragraph is correct) and its error class: misinterpretation,
hallucination or reasoning.

The pipeline does not write a CoT here; it formalizes the given trace. This module supplies the
FOL prompt (each line tagged with its source paragraph, so flagged lines give a predicted error
step), a commonsense version of the fact/rule check, and the dataset loader.

Data: https://huggingface.co/datasets/sapienzanlp/ReTraceQA, saved to data/retraceqa/ on first use.
"""

import json
import os
import re

from main_pipeline.main import Task, STRUCTURED_FOL_TEMPLATE, COT_REPAIR_TEMPLATE, FOL_REPAIR_TEMPLATE
from main_pipeline.verify import verify_fol as _verify_fol

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "data", "retraceqa")
HF_DATASET = "sapienzanlp/ReTraceQA"
SUBSETS = ("commonsenseqa", "openbookqa", "qasc", "strategyqa")
ERROR_CLASSES = ("misinterpretation", "hallucination", "reasoning")


def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence of {old[:60]!r} in the base template")
    return text.replace(old, new)


# ─── Data ─────────────────────────────────────────────────────────────────────

def _download(subset: str, path: str):
    from datasets import load_dataset
    rows = load_dataset(HF_DATASET, subset, split="train")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def format_question(row: dict) -> str:
    if row["choices"]:
        return f"Question: {row['question'].strip()}\nChoices:\n{row['choices'].strip()}"
    return f"Question: {row['question'].strip()}\nAnswer yes or no."


def gold_answer(row: dict) -> str:
    if isinstance(row["answer"], bool):
        return "yes" if row["answer"] else "no"
    return str(row["answer"]).strip().upper()


def load_retraceqa(subsets=SUBSETS, data_dir: str = DATA_DIR) -> list[dict]:
    """ReTraceQA rows with id, question, trace, gold answer and the human first-error annotation."""
    items = []
    for subset in subsets:
        path = os.path.join(data_dir, f"{subset}.jsonl")
        if not os.path.exists(path):
            _download(subset, path)
        with open(path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for i, r in enumerate(rows):
            if r["annotation"] is None:
                continue
            items.append({
                "id": f"{subset}_{i:04d}",
                "subset": subset,
                "question": format_question(r),
                "answer": gold_answer(r),
                "facts": r["facts"],
                "trace": r["model_output"],
                "num_paragraphs": len(re.findall(r"<paragraph_\d+>", r["model_output"])),
                "first_error": int(r["annotation"]),
                "error_class": r["error_class"],
                "trace_model": r["model_name"],
            })
    return items


def questions_for_verify(subsets=SUBSETS, data_dir: str = DATA_DIR) -> list[dict]:
    """Unique questions from ReTraceQA's source datasets (one item per question; drops the SLM traces)."""
    seen = set()
    out = []
    for it in load_retraceqa(subsets, data_dir):
        key = " ".join(it["question"].split())
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "id": it["id"],
            "subset": it["subset"],
            "question": it["question"],
            "answer": it["answer"],
        })
    return out


def extract_answer(text: str) -> str:
    """Choice letter or yes/no from an explicit 'answer is X', or '' (the traces are free-form)."""
    m = re.findall(r"answer is\s*:?\s*\**\s*\(?([A-H]|yes|no)\b", text or "", re.I)
    if not m:
        return ""
    return m[-1].lower() if m[-1].lower() in ("yes", "no") else m[-1].upper()


ANSWER_EXTRACTION_PROMPT = '''\
Below is a question and a model's solution. What final answer does the solution give?
Reply with only the choice letter (e.g. B), or yes / no for a yes/no question, or none if the solution
gives no single final answer.

{question}

=== SOLUTION ===
{trace}
'''


# ─── Prompts ──────────────────────────────────────────────────────────────────

COT_PROMPT = '''\
You are an expert in commonsense question answering. Reason step by step. Put each step in its own short
paragraph (blank line between steps). End with exactly one line of the form:
The answer is: X
where X is the choice letter (A, B, C, ...) or yes / no for a yes/no question.

{question}
'''

_CS_VOCABULARY = '''\
Use one predicate per property or relation the reasoning talks about (e.g. ReflectsHeat(x), NamedAfter(x, y)),
not a generic predicate that takes the property as an argument. Answer choices are constants (choice_a,
choice_b, ...), and Answer(x) means x is the correct choice. Choose them'''

_CS_FACTS = '''\
Ground formulas about specific things: what the question and its choices say, and specific claims the
reasoning makes about particular entities (e.g. "March is named after Mars" :: NamedAfter(march, mars)).
No quantifiers. A fact may be a negation, or a disjunction over the choices such as
"exactly one choice is the answer". Write each claim the way the reasoning states it, even if it is false.'''

_CS_RULES = '''\
Universally quantified formulas for the general knowledge the reasoning uses ("light colors reflect heat",
"anything that causes grief is painful"). Every rule MUST start with ∀. Write each one the way the reasoning
states or relies on it, even if it is false or overgeneralized.
If a step only follows with an unstated general assumption, add that assumption as a RULE, written as the
reasoning implicitly means it. Do not add assumptions the reasoning does not rely on.'''

_CS_NOTES = '''\
=== COMMONSENSE REASONING TRACES ===
If the reasoning is split into <paragraph_N> blocks, start every gloss with that paragraph's tag, e.g.
"FACT-2: [P3] Ecru is a very light color :: LightColor(ecru)". If there are no paragraph tags, treat each
blank-line-separated block (or each numbered step) as P0, P1, P2, ... and tag lines the same way.
An unstated assumption gets the tag of the step that relies on it. Steps that only restate the question or
announce a plan need no lines.
- Do not correct the reasoning: a false claim stays a FACT or RULE, and a step that does not follow stays an
  INFERENCE citing what the reasoning cites. These are checked separately.
- For multiple choice, the last inference is Answer(<chosen choice>). For yes/no, it is the claim the question
  asks about, or its negation.
- There is no arithmetic in most traces; leave ## OPERATIONS empty unless the reasoning calculates.

'''

FOL_TEMPLATE = _replace_once(
    STRUCTURED_FOL_TEMPLATE,
    "Ground atomic formulas taken directly from the question. No quantifiers.\n"
    "Each fact is one atomic predicate applied to constants.",
    _CS_FACTS,
)
FOL_TEMPLATE = _replace_once(
    FOL_TEMPLATE,
    "Universally quantified formulas — usually implications, but also disjunctions when the reasoning appeals to an\n"
    "exhaustive case split — that encode external, linguistic, or basic mathematical knowledge.\n"
    "Every rule MUST start with ∀. These are general principles, not story-specific.",
    _CS_RULES,
)
FOL_TEMPLATE = _replace_once(FOL_TEMPLATE, "Keep it small: AT MOST 5 predicates. Choose them", _CS_VOCABULARY)
FOL_TEMPLATE = _replace_once(FOL_TEMPLATE, "are always available, do not count toward the limit, and must NOT",
                             "are always available and must NOT")
FOL_TEMPLATE = _replace_once(
    FOL_TEMPLATE,
    "=== CHAIN OF THOUGHT REASONING TO CONVERT ===",
    _CS_NOTES + "=== CHAIN OF THOUGHT REASONING TO CONVERT ===",
)

VERIFY_PROMPT = '''\
You are a careful verifier of commonsense reasoning. You are given a question (with answer choices, or a
yes/no question) and a structured extraction of a model's reasoning containing FACTS (claims about the
question, its choices, or specific entities) and RULES (general knowledge the reasoning uses). Each line
starts with a [P<n>] tag naming the paragraph it comes from; ignore the tags when judging.

Judge MEANING, not formatting. The inferences are checked separately by a theorem prover.

**A) Fact Grounding** — Is each FACT a correct reading of the question, or true of the world?
- SUPPORTED: the question or choices state it in any equivalent wording, it correctly describes what is
  asked or what a choice means, or it is a true, well-established fact about the entities involved.
- UNSUPPORTED: it misreads the question or a choice, refers to a choice that does not exist, or states
  something about the world that is false or unverifiable.

**B) Rule Validity** — Is each RULE true general knowledge or a principle of logic?
- PLAUSIBLE: it holds in general or in the typical case that the question is about, or it is logically
  valid on its own. Commonsense generalizations with rare exceptions are PLAUSIBLE.
- IMPLAUSIBLE: it is false, holds only rarely, reverses a real relationship (e.g. a converse), or draws a
  connection between concepts that does not hold.

Style is NEVER a reason for UNSUPPORTED or IMPLAUSIBLE: predicate names, argument order, and notation
choices do not matter. Do not flag a line because the reasoning reaches a wrong answer; flag only lines
that are themselves wrong.

=== QUESTION ===
{story}

=== FACTS ===
{facts}

=== RULES ===
{rules}

For each FACT, respond with exactly one line:
FACT-N: SUPPORTED
or
FACT-N: UNSUPPORTED — <brief explanation>

Then for each RULE, respond with exactly one line:
RULE-N: PLAUSIBLE
or
RULE-N: IMPLAUSIBLE — <brief explanation>

Output ONLY these lines, nothing else.'''


def verify_fol(question: str, structured_fol: str, client=None) -> tuple[bool, str]:
    return _verify_fol(question, structured_fol, client=client, prompt=VERIFY_PROMPT)


def paragraph_of(gloss: str):
    """The paragraph index from a gloss's leading [P<n>] tag, or None."""
    m = re.match(r"\s*\[P(\d+)\]", gloss or "")
    return int(m.group(1)) if m else None


def predicted_first_error(flagged: bool, tree: dict):
    """-1 if not flagged, else the earliest paragraph among the flagged lines (None if none is tagged)."""
    if not flagged:
        return -1
    paragraphs = [p for p in (paragraph_of(tree["nodes"][e["node"]]["gloss"]) for e in tree["errors"])
                  if p is not None]
    return min(paragraphs) if paragraphs else None


RETRACEQA_TASK = Task(
    cot_prompt=COT_PROMPT,
    fol_template=FOL_TEMPLATE,
    cot_repair_template=COT_REPAIR_TEMPLATE,
    fol_repair_template=FOL_REPAIR_TEMPLATE,
    extract_answer=extract_answer,
    verify_fol=verify_fol,
)
