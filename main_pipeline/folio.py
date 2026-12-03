"""
FOLIO task for the main pipeline: premises plus a conclusion, answered True, False, or Uncertain.

The pipeline loop (verify_benchmark.run_verify_only) is unchanged; this module supplies the FOLIO
prompts, the label extraction, a logic version of the fact/rule check, and the dataset loader.
Scoring the extracted FOL against FOLIO's annotated FOL is in main_pipeline/folio_score.py.

Data: FOLIO v0.0 validation split from https://github.com/Yale-LILY/FOLIO (204 items, the only
public split with conclusion FOL). It is downloaded to data/folio/ on first use.
"""

import json
import os
import re
import urllib.request

from main_pipeline.main import Task, STRUCTURED_FOL_TEMPLATE, COT_REPAIR_TEMPLATE, FOL_REPAIR_TEMPLATE
from main_pipeline.verify import verify_fol as _verify_fol

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET = os.path.join(SCRIPT_DIR, "..", "data", "folio", "folio-validation.jsonl")
FOLIO_URL = "https://raw.githubusercontent.com/Yale-LILY/FOLIO/main/data/v0.0/folio-validation.jsonl"
LABELS = ("True", "False", "Uncertain")


def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence of {old[:60]!r} in the base template")
    return text.replace(old, new)


# ─── Data ─────────────────────────────────────────────────────────────────────

def format_question(row: dict) -> str:
    premises = "\n".join(f"{i}. {p.strip()}" for i, p in enumerate(row["premises"], 1))
    return f"Premises:\n{premises}\n\nConclusion: {row['conclusion'].strip()}"


def load_folio(path: str = DEFAULT_DATASET, start: int = 0, num_problems: int = None,
               labels=None) -> list[dict]:
    """FOLIO rows with id, question, answer (the gold label) and the annotated FOL."""
    if not os.path.exists(path) and os.path.abspath(path) == os.path.abspath(DEFAULT_DATASET):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(FOLIO_URL, path)
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    items = [
        {
            "id": f"folio_{i:04d}",
            "question": format_question(r),
            "answer": r["label"],
            "premises": r["premises"],
            "conclusion": r["conclusion"],
            "premises_fol": r["premises-FOL"],
            "conclusion_fol": r["conclusion-FOL"],
        }
        for i, r in enumerate(rows, 1)
    ]
    if labels:
        items = [it for it in items if it["answer"] in labels]
    items = items[start:]
    return items[:num_problems] if num_problems is not None else items


def extract_answer(text: str) -> str:
    """True / False / Uncertain from the last 'The answer is: X', or '' if there is none."""
    matches = re.findall(r"answer is\s*:?\s*\**\s*(true|false|uncertain|unknown)\b", text or "", re.I)
    if not matches:
        return ""
    answer = matches[-1].capitalize()
    return "Uncertain" if answer == "Unknown" else answer


# ─── Prompts ──────────────────────────────────────────────────────────────────

COT_PROMPT = '''\
I will give you a list of premises and a conclusion. Decide whether the conclusion is True (it follows from the premises), False (its negation follows from the premises), or Uncertain (neither follows). Use only the premises, not outside knowledge.

Provide a logical argument for the answer. Explain every step of your logical reasoning in the format of a logical syllogism where each premise follows from the previous one, with enough context where I can understand your logic even without the full problem.

End your response with The answer is: X where X is True, False, or Uncertain, with no other text after it. So your formatting should be:
EXPLANATION
The answer is: X

Here is the problem:

{question}
'''

_FOLIO_FACTS = '''\
Ground formulas taken directly from the premises. No quantifiers.
A fact is usually one atomic predicate applied to constants, or its negation. When a premise is a compound
statement about specific individuals (e.g. "Bonnie either both attends and is engaged, or neither"), write
that premise as one ground fact with ¬, ∧, ∨, ⊕ or → rather than splitting or simplifying it.'''

_FOLIO_NOTES = '''\
=== PREMISE / CONCLUSION PROBLEMS ===
The question gives numbered premises and asks whether a conclusion is True, False, or Uncertain.
- Quantified premises ("All ...", "If people ...", "No one ...") are RULES, even though they are specific to
  the story. Keep their meaning exactly, including "either ... or" (⊕ when the premise means exactly one).
  Write them as quantified rules; do not replace a premise with its instance for one individual.
- If the reasoning says True, the last inference is the conclusion itself.
- If the reasoning says False, the last inference is the negation of the conclusion.
- If the reasoning says Uncertain, end with the last thing the reasoning actually derives; do not assert the
  conclusion or its negation.

'''

_FOLIO_VOCABULARY = '''\
Use one predicate per property or relation that the premises mention (e.g. TalentShows(x), Chaperone(x)),
not a generic predicate that takes the property as an argument (not Has(x, talent_shows)). Choose them'''

FOL_TEMPLATE = _replace_once(
    STRUCTURED_FOL_TEMPLATE,
    "Ground atomic formulas taken directly from the question. No quantifiers.\n"
    "Each fact is one atomic predicate applied to constants.",
    _FOLIO_FACTS,
)
FOL_TEMPLATE = _replace_once(FOL_TEMPLATE, "Keep it small: AT MOST 5 predicates. Choose them", _FOLIO_VOCABULARY)
FOL_TEMPLATE = _replace_once(FOL_TEMPLATE, "are always available, do not count toward the limit, and must NOT",
                             "are always available and must NOT")
FOL_TEMPLATE = _replace_once(
    FOL_TEMPLATE,
    "=== CHAIN OF THOUGHT REASONING TO CONVERT ===",
    _FOLIO_NOTES + "=== CHAIN OF THOUGHT REASONING TO CONVERT ===",
)

VERIFY_PROMPT = '''\
You are a careful verifier of logical reasoning. You are given a problem (premises and a conclusion) and a
structured extraction of a model's reasoning containing FACTS (ground statements claimed to come from the
premises) and RULES (quantified statements or logical principles the reasoning uses).

Judge MEANING, not formatting. The inferences are checked separately by a theorem prover.

**A) Fact Grounding** — Is each FACT stated in, or an obvious direct consequence of, the premises?
- SUPPORTED: a premise states it, in any equivalent wording, or it follows directly from one premise
  (e.g. one half of a conjunction).
- UNSUPPORTED: it adds information the premises do not give, misreads a premise, or assumes something the
  premises leave open.

**B) Rule Validity** — Is each RULE a premise or a principle of pure logic?
- PLAUSIBLE: it restates a premise (in any equivalent wording) or is logically valid on its own.
- IMPLAUSIBLE: neither. For example the converse or inverse of a premise, "some" turned into "all", an
  "either ... or" read as inclusive when the premise means exactly one (or the reverse), or outside world
  knowledge that the premises do not provide.

Style is NEVER a reason for UNSUPPORTED or IMPLAUSIBLE: predicate names, argument order, and notation
choices do not matter.

=== PROBLEM ===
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


FOLIO_TASK = Task(
    cot_prompt=COT_PROMPT,
    fol_template=FOL_TEMPLATE,
    cot_repair_template=_replace_once(COT_REPAIR_TEMPLATE, "The answer is: X",
                                      "The answer is: X\nwhere X is True, False, or Uncertain."),
    fol_repair_template=FOL_REPAIR_TEMPLATE,
    extract_answer=extract_answer,
    verify_fol=verify_fol,
)
