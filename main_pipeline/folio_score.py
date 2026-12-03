"""
Score the pipeline's structured FOL for a FOLIO item against FOLIO's annotated FOL.

The two formalizations use different predicate and constant names, so an LLM first maps each
extracted symbol to a formula over the gold symbols (by meaning only, never by whether the
formulas agree). Everything after that is Vampire:

  gold_label           gold premises vs. gold conclusion: does the annotation reproduce its own
                       label? (FOLIO v0.0 has some annotation errors; those items are flagged.)
  premise_recall       which gold premises the extracted FACTS + RULES entail
  premise_soundness    which extracted FACTS + RULES the gold premises entail
                       (an unsupported one is a misreading, an invented rule, or outside knowledge)
  inferences           which extracted INFs the gold premises entail, i.e. which claimed steps are
                       actually true given the problem
  conclusion           for a True / False answer, the last INF against the gold conclusion (or its
                       negation): equivalent, stronger, weaker, or different
  extracted_label      the label the extracted FACTS + RULES give the gold conclusion; it matches the
                       gold label when the reasoning formalized enough of the premises correctly

Unmapped extracted symbols are kept under an "ext_" prefix, so a statement using one cannot be
entailed by the gold premises and cannot entail a gold premise.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor

from main_pipeline.fol_logic import (
    ParseError, entailment_problem, parse_formula, placeholders, structured_lines, substitute, symbols,
)

PROVER_TIMEOUT_S = 10
UNMAPPED_PREFIX = "ext_"

ALIGN_PROMPT = '''\
You are aligning two first-order logic vocabularies for the same problem so that a theorem prover can
compare the two formalizations.

The GOLD formalization was written by annotators. The EXTRACTED formalization was produced from a model's
reasoning and may contain mistakes. Your job is NOT to fix or judge those mistakes. Map each extracted
symbol only by what it MEANS (use its description in ## VOCABULARY and the natural-language glosses),
never by whether the formulas that use it agree with the gold formulas.

=== PROBLEM ===
{question}

=== GOLD FORMULAS ===
{gold_formulas}

=== GOLD SYMBOLS ===
Predicates: {gold_predicates}
Constants: {gold_constants}

=== EXTRACTED FORMALIZATION ===
{structured_fol}

=== EXTRACTED SYMBOLS TO MAP ===
Predicates: {ext_predicates}
Constants: {ext_constants}

=== OUTPUT ===
Return one JSON object:
{{"predicates": {{"<extracted predicate or pattern>": "<template or null>", ...}},
 "constants": {{"<extracted constant>": "<gold constant or null>", ...}}}}

A predicate template is a formula over GOLD predicates and GOLD constants in which #1, #2, ... stand for
the extracted atom's 1st, 2nd, ... argument. Examples:
- same meaning and arguments:        "Student": "Students(#1)"
- arguments in the other order:      "TaughtBy": "Teaches(#2, #1)"
- an argument folded into the name:  "LikesMusic": "Likes(#1, music)"
- the negation of a gold predicate:  "NotStudent": "¬Students(#1)"
- exactly a combination of gold ones: "YoungStudent": "Young(#1) ∧ Students(#1)"
If an extracted predicate takes a property or category as an argument (e.g. Has(x, p) or Is(x, c)), map
each use with a pattern key that fixes that argument to the extracted constant, e.g.
  "Has(#1, talent_shows)": "TalentShows(#1)",  "Has(#1, student)": "Students(#1)"
Such property constants then need no entry under "constants".
Use ¬ ∧ ∨ ⊕ → ↔ and parentheses; no quantifiers. Use null when no gold symbol has the same meaning.
Every extracted symbol listed above must be covered. Output only the JSON.'''


def _signature(preds: dict) -> str:
    return ", ".join(f"{p}/{'|'.join(map(str, sorted(a)))}" for p, a in sorted(preds.items())) or "(none)"


def _parse_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in model output")
    return json.loads(text[start:end + 1])


def _parse_key(key: str, ext_preds: dict, ext_consts: set):
    """'Name' or a pattern like 'Has(#1, talent_shows)' -> (name, pattern or None, arity)."""
    if "(" not in key:
        if key not in ext_preds:
            raise ParseError(f"{key!r} is not an extracted predicate")
        return key, None, min(ext_preds[key])
    ast = parse_formula(key)
    if ast[0] != "atom" or ast[1] not in ext_preds or len(ast[2]) not in ext_preds[ast[1]]:
        raise ParseError(f"{key!r} is not an extracted predicate pattern")
    pattern = []
    for arg in ast[2]:
        if arg[0] == "ph":
            pattern.append(None)
        elif arg[0] == "const" and arg[1] in ext_consts:
            pattern.append(arg[1])
        else:
            raise ParseError(f"{key!r}: arguments must be #k or extracted constants")
    return ast[1], pattern, len(pattern)


def align(item: dict, structured_fol: str, ext_preds: dict, ext_consts: set,
          gold_preds: dict, gold_consts: set, client) -> dict:
    """Ask the client for a symbol mapping, then keep only well-formed entries."""
    gold_formulas = "\n".join(f"P{i}: {f}" for i, f in enumerate(item["premises_fol"], 1))
    gold_formulas += f"\nConclusion: {item['conclusion_fol']}"
    prompt = ALIGN_PROMPT.format(
        question=item["question"], gold_formulas=gold_formulas,
        gold_predicates=_signature(gold_preds), gold_constants=", ".join(sorted(gold_consts)) or "(none)",
        structured_fol=structured_fol, ext_predicates=_signature(ext_preds),
        ext_constants=", ".join(sorted(ext_consts)) or "(none)",
    )
    raw, mapping = "", {}
    for _ in range(2):
        raw = client.complete(prompt)
        try:
            mapping = _parse_json(raw)
            break
        except (ValueError, json.JSONDecodeError) as e:
            prompt += f"\n\nYour previous reply was not valid JSON ({e}). Return ONLY the JSON object."

    pred_map, templates, const_map, problems, pattern_consts = {}, {}, {}, [], set()
    for key, template in (mapping.get("predicates") or {}).items():
        if not template:
            continue
        try:
            name, pattern, arity = _parse_key(key, ext_preds, ext_consts)
            ast = parse_formula(template)
        except ParseError as e:
            problems.append(f"{key}: {e}")
            continue
        used_preds, used_consts = symbols(ast)
        bad = [p for p, a in used_preds.items() if p not in gold_preds or not a <= gold_preds[p]]
        bad += [c for c in used_consts if c not in gold_consts]
        if bad:
            problems.append(f"{key}: template {template!r} uses non-gold symbols {bad}")
            continue
        if max(placeholders(ast), default=0) > arity:
            problems.append(f"{key}: template {template!r} uses more arguments than {name} has")
            continue
        pred_map.setdefault(name, []).append((pattern, ast))
        templates[key] = template
        pattern_consts.update(c for c in pattern or [] if c)
    for entries in pred_map.values():
        entries.sort(key=lambda e: e[0] is None)
    for name, gold in (mapping.get("constants") or {}).items():
        if name not in ext_consts or not gold:
            continue
        if gold in gold_consts:
            const_map[name] = gold
        else:
            problems.append(f"{name}: {gold!r} is not a gold constant")
    for name, arities in ext_preds.items():
        if name not in pred_map and arities <= gold_preds.get(name, set()):
            n = min(arities)
            templates[name] = f"{name}({', '.join(f'#{k}' for k in range(1, n + 1))})" if n else name
            pred_map[name] = [(None, parse_formula(templates[name]))]
    for name in ext_consts & gold_consts:
        if name not in (mapping.get("constants") or {}):
            const_map[name] = name

    return {
        "predicates": templates,
        "constants": const_map,
        "unmapped_predicates": sorted(set(ext_preds) - set(pred_map)),
        "unmapped_constants": sorted(ext_consts - set(const_map) - pattern_consts),
        "problems": problems,
        "raw": raw,
        "_pred_ast": pred_map,
    }


def _label(pos: str, neg: str) -> str:
    if "contradictory_premises" in (pos, neg) or (pos == "proved" and neg == "proved"):
        return "contradictory"
    if pos == "proved":
        return "True"
    if neg == "proved":
        return "False"
    if pos == "not_proved" and neg == "not_proved":
        return "Uncertain"
    return "unknown"


def _conclusion_relation(forward: str, backward: str) -> str:
    """forward: the extracted conclusion entails the target; backward: the target entails it."""
    if forward == "proved" and backward == "proved":
        return "equivalent"
    if forward == "proved":
        return "stronger"
    if backward == "proved":
        return "weaker"
    if forward == "not_proved" and backward == "not_proved":
        return "different"
    return "unknown"


def score_against_gold(item: dict, structured_fol: str, cot_answer: str, client,
                       vampire: str, timeout: int = PROVER_TIMEOUT_S) -> dict:
    from graph_pipeline.prove import run_vampire

    out = {"gold_parse_errors": [], "extracted_parse_errors": []}

    gold_premises = []
    for i, f in enumerate(item["premises_fol"], 1):
        try:
            gold_premises.append((f"P{i}", f, parse_formula(f)))
        except ParseError as e:
            out["gold_parse_errors"].append(f"P{i}: {e}")
    try:
        gold_conclusion = parse_formula(item["conclusion_fol"])
    except ParseError as e:
        gold_conclusion = None
        out["gold_parse_errors"].append(f"conclusion: {e}")

    lines = structured_lines(structured_fol)
    ext = []
    for line in lines:
        if line["kind"] == "OP":
            continue
        try:
            ext.append({**line, "ast": parse_formula(line["formula"])})
        except ParseError as e:
            out["extracted_parse_errors"].append(f"{line['label']}: {e}")

    if out["gold_parse_errors"] or gold_conclusion is None:
        out["status"] = "gold_unparseable"
        return out
    if not ext:
        out["status"] = "no_extracted_fol"
        return out

    gold_preds, gold_consts = {}, set()
    for _, _, ast in gold_premises:
        symbols(ast, gold_preds, gold_consts)
    symbols(gold_conclusion, gold_preds, gold_consts)
    ext_preds, ext_consts = {}, set()
    for e in ext:
        symbols(e["ast"], ext_preds, ext_consts)

    alignment = align(item, structured_fol, ext_preds, ext_consts, gold_preds, gold_consts, client)
    pred_ast = alignment.pop("_pred_ast")
    for e in ext:
        e["mapped"] = substitute(e["ast"], pred_ast, alignment["constants"], UNMAPPED_PREFIX)
    out["alignment"] = alignment

    gold_axioms = [ast for _, _, ast in gold_premises]
    ext_axioms = [e["mapped"] for e in ext if e["kind"] in ("FACT", "RULE")]
    infs = [e for e in ext if e["kind"] == "INF"]
    target = None
    if infs and cot_answer in ("True", "False"):
        target = gold_conclusion if cot_answer == "True" else ("not", gold_conclusion)

    jobs = {
        "gold_pos": (gold_axioms, gold_conclusion),
        "gold_neg": (gold_axioms, ("not", gold_conclusion)),
        "ext_pos": (ext_axioms, gold_conclusion),
        "ext_neg": (ext_axioms, ("not", gold_conclusion)),
    }
    for name, _, ast in gold_premises:
        jobs[f"recall:{name}"] = (ext_axioms, ast)
    for e in ext:
        jobs[f"gold_entails:{e['label']}"] = (gold_axioms, e["mapped"])
    if target is not None:
        jobs["concl_fwd"] = ([infs[-1]["mapped"]], target)
        jobs["concl_back"] = ([target], infs[-1]["mapped"])

    def run(key):
        axioms, goal = jobs[key]
        return key, run_vampire(vampire, entailment_problem(axioms, goal), timeout)[0]

    with ThreadPoolExecutor(max_workers=8) as pool:
        status = dict(pool.map(run, jobs))

    out["gold_label"] = _label(status["gold_pos"], status["gold_neg"])
    out["gold_consistent"] = out["gold_label"] == item["answer"]
    out["extracted_label"] = _label(status["ext_pos"], status["ext_neg"])
    out["premise_recall"] = {name: status[f"recall:{name}"] for name, _, _ in gold_premises}
    out["premise_soundness"] = {e["label"]: status[f"gold_entails:{e['label']}"]
                                for e in ext if e["kind"] in ("FACT", "RULE")}
    out["inferences"] = {e["label"]: status[f"gold_entails:{e['label']}"] for e in infs}
    out["conclusion"] = (_conclusion_relation(status["concl_fwd"], status["concl_back"])
                         if target is not None else None)

    def frac(values):
        values = list(values)
        return round(sum(v == "proved" for v in values) / len(values), 4) if values else None

    out["recall"] = frac(out["premise_recall"].values())
    out["soundness"] = frac(out["premise_soundness"].values())
    out["inference_truth"] = frac(out["inferences"].values())
    out["status"] = "scored"
    return out


def score_report(item: dict, score: dict) -> str:
    """Plain-text version of score_against_gold's result for one item."""
    lines = [f"Gold label: {item['answer']}   status: {score['status']}"]
    for err in score.get("gold_parse_errors", []) + score.get("extracted_parse_errors", []):
        lines.append(f"  parse error: {err}")
    if score["status"] != "scored":
        return "\n".join(lines)
    a = score["alignment"]
    lines += [
        f"Gold FOL reproduces its label: {score['gold_consistent']} (Vampire says {score['gold_label']})",
        f"Label from extracted FACTS + RULES: {score['extracted_label']}",
        f"Conclusion (last INF vs. gold): {score['conclusion'] or 'n/a'}",
        "",
        "Symbol mapping:",
        *[f"  {p} -> {t}" for p, t in a["predicates"].items()],
        *[f"  {c} -> {g}" for c, g in a["constants"].items()],
        f"  unmapped: {', '.join(a['unmapped_predicates'] + a['unmapped_constants']) or 'none'}",
        *[f"  dropped: {p}" for p in a["problems"]],
        "",
        f"Gold premises entailed by extracted FACTS + RULES (recall {score['recall']}):",
        *[f"  {k}: {v}  {f}" for (k, v), f in zip(score["premise_recall"].items(), item["premises_fol"])],
        f"Extracted FACTS + RULES entailed by gold premises (soundness {score['soundness']}):",
        *[f"  {k}: {v}" for k, v in score["premise_soundness"].items()],
        f"Extracted INFs entailed by gold premises ({score['inference_truth']}):",
        *[f"  {k}: {v}" for k, v in score["inferences"].items()],
    ]
    return "\n".join(lines)
