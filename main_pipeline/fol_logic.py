"""
Parse the pipeline's Unicode first-order logic, and FOLIO's annotations (same notation), into a
small AST, rename symbols in it, and print it as TPTP FOF.

Precedence, tightest first: ¬, ∧, then ∨ and ⊕, then →, then ↔ / ⟷. → is right-associative.
A quantifier's scope extends as far right as possible, so ∀x P(x) → Q(x) binds both x's.
An identifier bound by an enclosing quantifier is a variable; any other identifier in argument
position is a constant, or a function if it is applied to arguments. #1, #2, ... are
placeholders, used in symbol-mapping templates.

AST:
  formulas: ("atom", pred, [terms]), ("not", f), (op, a, b) for op in BINARY,
            ("forall" | "exists", [vars], f)
  terms:    ("var", name), ("const", name), ("fn", name, [terms]), ("ph", k)
"""

import re

BINARY = {"and": "&", "or": "|", "xor": "<~>", "imp": "=>", "iff": "<=>"}
SYMBOLS = {"∀": "forall", "∃": "exists", "¬": "not", "∧": "and", "∨": "or", "⊕": "xor",
           "→": "imp", "↔": "iff", "⟷": "iff", "->": "imp", "<->": "iff", "&": "and", "|": "or",
           "~": "not", "(": "(", ")": ")", ",": ",", ":": ":"}
TOKEN_RE = re.compile(r"\s*(?:(?P<sym><->|->|[∀∃¬∧∨⊕→↔⟷&|~(),:])"
                      r"|(?P<id>-?\d[\w.]*|[A-Za-z_#][\w’'.#]*))")
PLACEHOLDER_RE = re.compile(r"^#(\d+)$")


class ParseError(ValueError):
    pass


def tokenize(text: str) -> list[tuple[str, str]]:
    text = text.strip().rstrip(".").strip()
    tokens, pos = [], 0
    while pos < len(text):
        m = TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            if text[pos:].strip() == "":
                break
            raise ParseError(f"unexpected character {text[pos]!r} at {pos} in {text!r}")
        if m.group("sym"):
            tokens.append(("sym", SYMBOLS[m.group("sym")]))
        else:
            tokens.append(("id", m.group("id")))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, text: str):
        self.text = text
        self.tokens = tokenize(text)
        self.i = 0
        self.bound: list[str] = []

    def peek(self, offset=0):
        j = self.i + offset
        return self.tokens[j] if j < len(self.tokens) else (None, None)

    def take(self, kind=None, value=None):
        tok = self.peek()
        if tok[0] is None or (kind and tok[0] != kind) or (value and tok[1] != value):
            want = value or kind or "a token"
            raise ParseError(f"expected {want}, got {tok[1]!r} in {self.text!r}")
        self.i += 1
        return tok

    def at(self, *values):
        tok = self.peek()
        return tok[0] == "sym" and tok[1] in values

    def parse(self):
        if not self.tokens:
            raise ParseError("empty formula")
        f = self.iff()
        if self.i != len(self.tokens):
            raise ParseError(f"unexpected {self.peek()[1]!r} in {self.text!r}")
        return f

    def iff(self):
        f = self.imp()
        while self.at("iff"):
            self.take()
            f = ("iff", f, self.imp())
        return f

    def imp(self):
        f = self.disj()
        if self.at("imp"):
            self.take()
            return ("imp", f, self.imp())
        return f

    def disj(self):
        f = self.conj()
        while self.at("or", "xor"):
            op = self.take()[1]
            f = (op, f, self.conj())
        return f

    def conj(self):
        f = self.unary()
        while self.at("and"):
            self.take()
            f = ("and", f, self.unary())
        return f

    def unary(self):
        if self.at("not"):
            self.take()
            return ("not", self.unary())
        if self.at("forall", "exists"):
            return self.quantified()
        if self.at("("):
            self.take()
            f = self.iff()
            self.take("sym", ")")
            return f
        return self.atom()

    def quantified(self):
        quant = self.take()[1]
        names = [self.take("id")[1]]
        while self.at(","):
            self.take()
            names.append(self.take("id")[1])
        if self.at(":"):
            self.take()
        self.bound.extend(names)
        body = self.iff()
        del self.bound[-len(names):]
        return (quant, names, body)

    def atom(self):
        name = self.take("id")[1]
        return ("atom", name, self.args())

    def args(self):
        if not self.at("("):
            return []
        self.take()
        args = [self.term()]
        while self.at(","):
            self.take()
            args.append(self.term())
        self.take("sym", ")")
        return args

    def term(self):
        name = self.take("id")[1]
        m = PLACEHOLDER_RE.match(name)
        if m:
            return ("ph", int(m.group(1)))
        if self.at("("):
            return ("fn", name, self.args())
        return ("var", name) if name in self.bound else ("const", name)


def parse_formula(text: str):
    return _Parser(text).parse()


# ─── Symbols and renaming ─────────────────────────────────────────────────────

def symbols(f, preds=None, consts=None):
    """Collect {predicate: {arities}} and {constants} used in a formula."""
    preds = {} if preds is None else preds
    consts = set() if consts is None else consts

    def term(t):
        if t[0] == "const":
            consts.add(t[1])
        elif t[0] == "fn":
            for a in t[2]:
                term(a)

    def walk(g):
        kind = g[0]
        if kind == "atom":
            preds.setdefault(g[1], set()).add(len(g[2]))
            for a in g[2]:
                term(a)
        elif kind == "not":
            walk(g[1])
        elif kind in BINARY:
            walk(g[1])
            walk(g[2])
        else:
            walk(g[2])

    walk(f)
    return preds, consts


def substitute(f, pred_map: dict, const_map: dict, prefix: str = ""):
    """
    Rewrite a formula into another vocabulary. pred_map maps a predicate name to a list of
    (pattern, template) pairs: pattern is None (any atom of that predicate) or a list with a
    constant name or None per argument, and the template is a formula whose ("ph", k)
    placeholders stand for the atom's k-th argument. The first matching pair is used.
    const_map maps a constant name to a new name. Unmapped predicates, constants and functions
    get `prefix`.
    """
    def matches(pattern, args):
        return pattern is None or (len(pattern) == len(args) and all(
            p is None or (a[0] == "const" and a[1] == p) for p, a in zip(pattern, args)))

    def term(t):
        kind = t[0]
        if kind == "const":
            return ("const", const_map[t[1]]) if t[1] in const_map else ("const", prefix + t[1])
        if kind == "fn":
            return ("fn", prefix + t[1], [term(a) for a in t[2]])
        return t

    def fill(template, args):
        kind = template[0]
        if kind == "atom":
            return ("atom", template[1], [_fill_term(a, args) for a in template[2]])
        if kind == "not":
            return ("not", fill(template[1], args))
        if kind in BINARY:
            return (kind, fill(template[1], args), fill(template[2], args))
        return (kind, template[1], fill(template[2], args))

    def walk(g):
        kind = g[0]
        if kind == "atom":
            args = [term(a) for a in g[2]]
            for pattern, template in pred_map.get(g[1], []):
                if matches(pattern, g[2]):
                    return fill(template, args)
            return ("atom", prefix + g[1], args)
        if kind == "not":
            return ("not", walk(g[1]))
        if kind in BINARY:
            return (kind, walk(g[1]), walk(g[2]))
        return (kind, g[1], walk(g[2]))

    return walk(f)


def _fill_term(t, args):
    if t[0] == "ph":
        return args[t[1] - 1]
    if t[0] == "fn":
        return ("fn", t[1], [_fill_term(a, args) for a in t[2]])
    return t


def placeholders(f) -> set[int]:
    found = set()

    def term(t):
        if t[0] == "ph":
            found.add(t[1])
        elif t[0] == "fn":
            for a in t[2]:
                term(a)

    def walk(g):
        if g[0] == "atom":
            for a in g[2]:
                term(a)
        elif g[0] == "not":
            walk(g[1])
        elif g[0] in BINARY:
            walk(g[1])
            walk(g[2])
        else:
            walk(g[2])

    walk(f)
    return found


# ─── TPTP ─────────────────────────────────────────────────────────────────────

def _name(prefix: str, name: str) -> str:
    if name.startswith("-"):
        name = "neg" + name[1:]
    return prefix + re.sub(r"[^A-Za-z0-9_]", "_", name)


def _tptp_term(t) -> str:
    kind = t[0]
    if kind == "var":
        return _name("V_", t[1])
    if kind == "const":
        return _name("c_", t[1])
    if kind == "fn":
        return f"{_name('f_', t[1])}({', '.join(_tptp_term(a) for a in t[2])})"
    raise ValueError(f"unfilled placeholder #{t[1]}")


def to_tptp(f) -> str:
    kind = f[0]
    if kind == "atom":
        name = _name("p_", f[1])
        return f"{name}({', '.join(_tptp_term(a) for a in f[2])})" if f[2] else name
    if kind == "not":
        return f"~ ({to_tptp(f[1])})"
    if kind in BINARY:
        return f"({to_tptp(f[1])} {BINARY[kind]} {to_tptp(f[2])})"
    quant = "!" if kind == "forall" else "?"
    variables = ", ".join(_name("V_", v) for v in f[1])
    return f"{quant} [{variables}] : ({to_tptp(f[2])})"


def entailment_problem(axioms: list, goal) -> str:
    lines = [f"fof(a{i}, axiom, {to_tptp(a)})." for i, a in enumerate(axioms, 1)]
    lines.append(f"fof(goal, conjecture, {to_tptp(goal)}).")
    return "\n".join(lines) + "\n"


# ─── Structured FOL ───────────────────────────────────────────────────────────

LINE_RE = re.compile(r"^\s*((FACT|OP|RULE|INF)-\d+):\s*(.*?)\s*::\s*(.+?)\s*$", re.M)
TRAILING_NOTE_RE = re.compile(r"\s*\[[^\[\]]*\]\s*$")


def structured_lines(structured_fol: str) -> list[dict]:
    """FACT/OP/RULE/INF lines as {label, kind, gloss, formula}, without trailing [rule name] notes."""
    return [{"label": m.group(1), "kind": m.group(2), "gloss": m.group(3),
             "formula": TRAILING_NOTE_RE.sub("", m.group(4))}
            for m in LINE_RE.finditer(structured_fol or "")]
