"""
The ReTraceQA verification pipeline as a DSPy program, plus the metric GEPA optimizes.

Three prompts are optimizable: FOL extraction (retraceqa.FOL_TEMPLATE), the commonsense fact/rule judge
(retraceqa.VERIFY_PROMPT) and FOL-to-TPTP conversion (TPTP_TEMPLATE). The arithmetic and inference checks
are the existing prover code, and TPTP runs only if the judge and the arithmetic check pass, as in
verify_benchmark.run_verify_only. The metric compares the flag and the predicted first-error paragraph
with the human annotation.
"""

import re

import dspy

from formal_dspy import lm as _lm  # noqa: F401  (puts main_pipeline/ on sys.path)
from formal_dspy.program import ConvertTPTP, ExtractFOL, TPTP_INSTRUCTIONS, _strip_fences
from main_pipeline.arithmetic import check_operations
from main_pipeline.derivation_tree import build_derivation_tree
from main_pipeline.retraceqa import FOL_TEMPLATE, VERIFY_PROMPT, predicted_first_error
from main_pipeline.tptp import check_tptp, normalize_numbers

FOL_INSTRUCTIONS = FOL_TEMPLATE.split("=== CHAIN OF THOUGHT REASONING TO CONVERT ===")[0].strip()
JUDGE_INSTRUCTIONS = (VERIFY_PROMPT.split("=== QUESTION ===")[0].strip() + "\n\n"
                      + VERIFY_PROMPT.split("{rules}")[1].strip())


class JudgeFactsRules(dspy.Signature):
    question: str = dspy.InputField(desc="the question and its answer choices")
    facts: str = dspy.InputField(desc="FACT-N: [P<n>] gloss lines")
    rules: str = dspy.InputField(desc="RULE-N: [P<n>] gloss lines")
    report: str = dspy.OutputField(
        desc="one 'FACT-N: SUPPORTED' / 'FACT-N: UNSUPPORTED — reason' line per fact, then one "
             "'RULE-N: PLAUSIBLE' / 'RULE-N: IMPLAUSIBLE — reason' line per rule")


class RetraceVerifier(dspy.Module):
    def __init__(self, skip_tptp: bool = False):
        super().__init__()
        self.skip_tptp = skip_tptp
        self.extract_fol = dspy.Predict(ExtractFOL.with_instructions(FOL_INSTRUCTIONS))
        self.judge_lines = dspy.Predict(JudgeFactsRules.with_instructions(JUDGE_INSTRUCTIONS))
        self.to_tptp = dspy.Predict(ConvertTPTP.with_instructions(TPTP_INSTRUCTIONS))

    def extract(self, cot_text: str) -> str:
        return _strip_fences(self.extract_fol(cot_text=cot_text).structured_fol)

    def judge(self, question: str, structured_fol: str) -> tuple[bool, str]:
        """Same contract as verify.verify_fol: (has_errors, report)."""
        facts = re.findall(r"^(FACT-\d+):\s*(.+?)\s*::\s*(.+)$", structured_fol, re.M)
        rules = re.findall(r"^(RULE-\d+):\s*(.+?)\s*::\s*(.+)$", structured_fol, re.M)
        if not facts and not rules:
            return True, "No FACT or RULE lines found in the structured FOL."
        report = self.judge_lines(question=question,
                                  facts="\n".join(f"{label}: {gloss}" for label, gloss, _ in facts),
                                  rules="\n".join(f"{label}: {gloss}" for label, gloss, _ in rules)).report
        report = _strip_fences(report)
        return any("UNSUPPORTED" in l or "IMPLAUSIBLE" in l for l in report.splitlines()), report

    def convert(self, structured_fol: str) -> str:
        return normalize_numbers(_strip_fences(self.to_tptp(structured_fol=structured_fol).tptp))

    def forward(self, question: str, cot_text: str):
        fol = self.extract(cot_text)
        verify_errors, verify_report = self.judge(question, fol)
        arith_errors, arith_report, _ = check_operations(fol)
        tptp_errors, tptp_report = False, ""
        if not (verify_errors or arith_errors or self.skip_tptp):
            result = check_tptp(self.convert(fol))
            tptp_errors, tptp_report = result["has_errors"], result["report"]
        flagged = bool(verify_errors or arith_errors or tptp_errors)
        tree = build_derivation_tree(fol, verify_report, tptp_report, arith_report)
        return dspy.Prediction(structured_fol=fol, verify_report=verify_report, arithmetic_report=arith_report,
                               tptp_report=tptp_report, flagged=flagged, errors=tree["errors"],
                               nodes=tree["nodes"], predicted_first_error=predicted_first_error(flagged, tree))


# ─── Metric ───────────────────────────────────────────────────────────────────

WRONG_PARAGRAPH_SCORE = 0.5

ERROR_CLASS_MEANING = {
    "misinterpretation": "the trace misreads the question, a choice, or an earlier step",
    "hallucination": "the trace states false or unverifiable world knowledge",
    "reasoning": "the facts are right but a step does not follow from them",
}


def score_prediction(gold, pred) -> tuple[float, str]:
    """
    Correct trace: 1 if not flagged, else 0.
    Flawed trace:  1 if flagged at the annotated paragraph, 0.5 if flagged elsewhere (or at no tagged
                   paragraph), 0 if not flagged.
    """
    if getattr(pred, "flagged", None) is None:
        return 0.0, "failed"
    if gold.first_error < 0:
        return (0.0, "false_positive") if pred.flagged else (1.0, "true_negative")
    if not pred.flagged:
        return 0.0, "missed"
    if pred.predicted_first_error == gold.first_error:
        return 1.0, "exact"
    return WRONG_PARAGRAPH_SCORE, "wrong_paragraph"


def metric(gold, pred, trace=None) -> float:
    return score_prediction(gold, pred)[0]


def _clip(text: str, n: int = 2000) -> str:
    return text if len(text) <= n else text[:n] + "\n... [truncated]"


def _paragraph(cot_text: str, n: int) -> str:
    m = re.search(rf"<paragraph_{n}>\s*(.*?)\s*</paragraph_{n}>", cot_text, re.S)
    return m.group(1) if m else "(not found)"


def feedback_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    score, outcome = score_prediction(gold, pred)
    if outcome == "failed":
        return dspy.Prediction(score=0.0, feedback="The program failed before producing a checkable "
                               "result: a model output could not be parsed into its output field.")
    if gold.first_error < 0:
        truth = ("Human annotators found EVERY paragraph of this trace correct. A good verification flags "
                 "nothing: each fact is supported, each rule plausible, each inference proved.")
    else:
        truth = (f"Human annotators found the FIRST error in paragraph {gold.first_error} "
                 f"({gold.error_class}: {ERROR_CLASS_MEANING.get(gold.error_class, '')}). That paragraph "
                 f"reads: \"{_paragraph(gold.cot_text, gold.first_error)}\". A good verification flags a "
                 f"line tagged [P{gold.first_error}] and nothing in an earlier paragraph.")
    flagged = "; ".join(f"{e['node']} {pred.nodes[e['node']]['gloss']} ({e['stage']}: {e['message']})"
                        for e in pred.errors) or ("flagged with no specific line" if pred.flagged else "none")
    lines = [truth,
             f"Outcome: {outcome}. Predicted first error paragraph: {pred.predicted_first_error}. "
             f"Flagged lines: {flagged}",
             "The prompts must work on unseen questions: write general guidance, never facts about this "
             "particular question or its answer."]
    if pred_name in (None, "extract_fol"):
        lines.append("Structured FOL extracted from the trace:\n" + _clip(pred.structured_fol))
    if pred_name in (None, "judge_lines"):
        lines.append("Fact/rule judge report:\n" + _clip(pred.verify_report))
    if pred_name in (None, "to_tptp"):
        lines.append("Inference check:\n" + (_clip(pred.tptp_report) if pred.tptp_report else
                                             "not run (the judge or arithmetic check already flagged the trace)"))
    return dspy.Prediction(score=score, feedback="\n\n".join(lines))
