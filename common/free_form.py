"""
Free-form scorer for word_problem and visual_problem answers.

Used by common/extraction.py (live runs and --rescore). MCQ and entailment
scoring do not use this module.

LaTeX is converted with brace matching and maths is evaluated by a small parser
(no eval()). The matching rule follows the TYPE of the gold answer: coordinate,
equation, list, ratio, named values, expression with variables, number, or
label/word. Numeric tolerance is 0.5% (relative).
"""

import csv
import math
import os
import random
import re
import unicodedata

from common.answer_match import parse_relation, relations_match

REL_TOL = 0.005          # 0.5% : allows rounding and pi = 22/7, rejects near misses
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
EMPTY = ("", "nan", "None")


def nfd(text):
    """One Unicode form for Bangla letters such as য় / ড় (two encodings exist)."""
    return unicodedata.normalize("NFD", text)


# ─────────────────────────────────────────────────────────────
# 1. EXTRACTION
# ─────────────────────────────────────────────────────────────

MARKER = re.compile(nfd(
    r"(?:final\s+answer|answer|চূড়ান্ত\s+উত্তর|উত্তর)(?:\s*\([^()\n]{1,30}\)|\))?\s*\**\s*[:：ঃ]\s*\**"),
    re.IGNORECASE)

# A final answer announced without the "Answer:" marker: a heading of its own
# ("**Answer**", "### উত্তর") or "The final answer is ..." / "চূড়ান্ত উত্তর হলো ...".
STATED = re.compile(nfd(
    r"^[ \t]*(?:\*\*|\#+)[ \t*]*(?:final[ \t]+answer|answer|চূড়ান্ত[ \t]+উত্তর|উত্তর)[ \t*]*$|"
    r"\bfinal\s+answer\s+is\b[\s:]*|<\|begin_of_box\|>|"
    r"চূড়ান্ত\s+উত্তর\s+(?:হলো|হল|হচ্ছে)(?![\u0980-\u09FF])[\s:]*|"
    r"উত্তর\s+(?:হলো|হল|হচ্ছে)\s*[:：]\s*"),
    re.IGNORECASE | re.MULTILINE)
# Weaker wording, trusted only when the model finished its output.
STATED_WEAK = re.compile(nfd(
    r"\banswer\s+is\b[\s:]*|\b(?:answer|ans)\s*[:\-–]\s*|"
    r"উত্তর\s+(?:হলো|হল|হচ্ছে)(?![\u0980-\u09FF])[\s:]*"), re.IGNORECASE)
CONCLUSION = re.compile(nfd(
    r"(?:^\W*|[.।]\s+)(?:therefore|thus|hence|so|সুতরাং|অতএব|তাই)(?![\w\u0980-\u09FF])"), re.IGNORECASE)
REASONING = re.compile(nfd(
    r"^\W*(?:reasoning|reason|explanation|ব্যাখ্যা|বর্ণনা|প্রশ্ন)\s*\**\s*[:：]"), re.IGNORECASE)


def _braced(s, i):
    """s[i] == '{' -> (content, index after the closing brace)."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    return s[i + 1:], len(s)


_STOP_LINE = re.compile(
    r"^\s*(?:reasoning|explanation|note\b|therefore|so\b|thus\b|hence\b|this is|the final|"
    r"ব্যাখ্যা|কারণ)", re.IGNORECASE)


def _first_block(region):
    """Lines of the answer up to the first blank line or explanation."""
    kept = []
    for line in region.splitlines():
        bare = line.strip(" *_`")
        if bare in ("", "\\[", "\\]", "$$", "\\(", "\\)"):
            if kept and not bare:
                break
            continue
        if kept and _STOP_LINE.match(bare):
            break
        kept.append(bare)
    return " ".join(kept)


def _last_complete(pattern, s, truncated):
    """Answer after the last match of `pattern`.

    If the output was cut off, the text after the last match may be unfinished:
    it counts only when it is short and does not stop in the middle of a formula.
    A model that repeats 'Answer: 30 ... Answer: 3' until the limit answered 30."""
    tail = None
    for m in reversed(list(pattern.finditer(s))):
        region = s[m.end():]
        ans = _first_block(region)
        if not truncated:
            return ans
        if not ans:
            continue
        if len(region.split()) > len(ans.split()):          # more text follows it
            return ans if tail is None or ans.startswith(tail) else tail
        if tail is None:
            cut = _brief(ans)
            if cut.count("(") > cut.count(")") and " (" in cut:
                cut = cut[:cut.index(" (")]                  # '8/3 (or 2.6'
            if len(cut) <= 100 and not re.search(r"[-+*/=^({\\]\s*$", cut):
                tail = cut
    return tail or ""


def _brief(ans):
    """'30°। আমি এটা ...' -> '30°'. A long paragraph is reasoning, not an answer."""
    if len(ans) <= 200:
        return ans
    head = re.split(r"।\s|(?<=\D)\.\s|\s\(", ans)[0]
    return head if len(head) <= 80 else ""


def stated_answer(s, truncated):
    """Final answer of a text without 'Answer:' or \\boxed{}; '' if none was reached."""
    ans = _last_complete(STATED, s, truncated)
    if truncated or (ans and len(ans) <= 200):
        return _brief(ans)
    weak = _last_complete(STATED_WEAK, s, False)
    if weak and len(weak) <= 200:
        return weak
    lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip(" *$\\[]")]
    if not lines:
        return ""
    last = lines[-1]
    concluded = list(CONCLUSION.finditer(last))
    if concluded and len(last) - concluded[-1].end() <= 200:
        return last[concluded[-1].end():].strip(" ,")
    # a finished output that closes with one short sentence, or is nothing else
    if len(last) <= (200 if len(lines) == 1 else 120) and (len(lines) == 1 or last[-1] in ".।"):
        return last
    return _brief(ans or weak)


def extract_answer(raw, truncated=False):
    """The final answer the model states, or '' if it never reaches one.

    Last 'Answer:' / 'উত্তর:' marker, else last \\boxed{}, else another explicit
    statement (see stated_answer). Unfinished reasoning is never an answer.
    `truncated`: the output stopped because it hit the token limit."""
    if raw is None or str(raw).strip() in EMPTY:
        return ""
    s = re.sub(r"<think>.*?</think>", "", nfd(str(raw)), flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<think>.*", "", s, flags=re.DOTALL | re.IGNORECASE)   # unclosed
    s = re.sub(r"^.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE)  # close tag only
    if MARKER.search(s):
        ans = _last_complete(MARKER, s, truncated)
        ans = _brief(ans) if truncated else ans
        if REASONING.match(ans):                 # "Answer: Reasoning: ..."
            ans = stated_answer(REASONING.sub("", ans), truncated)
    elif "\\boxed{" in s:
        i = s.rindex("\\boxed{") + len("\\boxed")
        ans = _braced(s, i)[0]
    else:
        ans = stated_answer(s, truncated)
    return ans.strip().strip("*").strip()


# ─────────────────────────────────────────────────────────────
# 2. TEXT CLEAN-UP
# ─────────────────────────────────────────────────────────────

def _arg(s, i):
    """Read one LaTeX argument: {..} or a single character."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        return "", i
    return _braced(s, i) if s[i] == "{" else (s[i], i + 1)


def delatex(s):
    out, i = [], 0
    while i < len(s):
        m = re.compile(r"\\(?:[dt]?frac|sqrt|boxed|text(?:bf|rm|it)?|mathrm|mathbf|operatorname)"
                       r"(?![a-zA-Z])").match(s, i)
        if not m:
            out.append(s[i])
            i += 1
            continue
        name, i = m.group()[1:], m.end()
        a, i = _arg(s, i)
        if name.endswith("frac"):
            b, i = _arg(s, i)
            a, b = delatex(a), delatex(b)
            whole = re.search(r"\d\s*$", "".join(out))
            if whole and a.isdigit() and b.isdigit() and int(a) < int(b):
                out.append(f" ⊕({a}/{b})")                  # mixed number 598 6/7
            else:
                out.append(f"(({a})/({b}))")
        elif name == "sqrt":
            out.append(f"√({delatex(a)})")
        elif name == "boxed":
            out.append(" " + delatex(a) + " ")
        else:
            out.append(" " + delatex(a))
    return "".join(out)


UNITS = [
    r"(?:বর্গ|ঘন)(?!\w*ক্ষেত্র)",
    r"সে\s*\.?\s*মি\s*\.?", r"কি\s*\.?\s*মি\s*\.?", r"সেন্টিমিটার", r"মিটার", r"মি\s*\.",
    r"একক", r"ডিগ্রি", r"প্রায়", r"প্রায়",
    r"(?<![a-zA-Z])(?:square|sq\.?|cubic)(?![a-zA-Z])",
    r"(?<![a-zA-Z])(?:centimet(?:er|re)s?|kilomet(?:er|re)s?|met(?:er|re)s?|units?|degrees?|cm|km|mm|m)(?![a-zA-Z])",
]
UNIT_RE = re.compile(nfd("(?:" + "|".join(UNITS) + r")(?:\s*\^?\s*[23²³](?![\d.]))?"))


def clean(s, keep_units=False):
    """LaTeX/Unicode/Bangla-digit clean-up. Units become ';' separators."""
    s = nfd(str(s)).translate(BN_DIGITS).replace("{,}", ",")
    s = re.sub(r"(?<![a-zA-Z\\])sqrt\s*(?=\{)", r"\\sqrt", s)       # 2sqrt{3}
    s = re.sub(r"(?<![a-zA-Z\\])sqrt\s*(?=[(0-9])", "√", s)
    s = re.sub(r"[\u200b-\u200d\ufeff]", "", s)
    s = re.sub(r"\\[\[\]\(\)]|\$|\*\*", " ", s)
    s = re.sub(r"\\(?:left|right|displaystyle|quad|qquad)(?![a-zA-Z])|\\[,;:! ]", " ", s)
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?|\\degree", "°", s)
    for tex, uni in (("pi", "π"), ("approx", "≈"), ("angle", "∠"), ("times", "×"),
                     ("cdot", "×"), ("div", "÷"), ("theta", "θ"), ("alpha", "α"),
                     ("triangle", "△"), ("perp", "⊥"), ("sin", "sin "), ("cos", "cos "),
                     ("tan", "tan "), ("cot", "cot "), ("sec", "sec "), ("csc", "csc "),
                     ("cosec", "cosec ")):
        s = re.sub(rf"\\{tex}(?![a-zA-Z])", uni, s)
    s = delatex(s)
    s = s.replace("−", "-").replace("–", "-").replace("×", "*").replace("÷", "/")
    if not keep_units:
        s = UNIT_RE.sub(" ; ", s)
    s = re.sub(r"(\d)\s+(\d+)/(\d+)", r"\1 ⊕(\2/\3)", s)          # 598 6/7
    s = re.sub(r"(?<![\d(,/])(\d{1,3}),(\d{3})(?![\d)/])", r"\1\2", s)  # 1,250
    s = re.sub(r"\\[a-zA-Z]+|\\", " ", s)
    s = s.replace("{", " ").replace("}", " ")
    return re.sub(r"\s+", " ", s).strip(" .।*")


# ─────────────────────────────────────────────────────────────
# 3. EXPRESSION PARSER  (+ - * / ^ √ π, implicit multiplication)
# ─────────────────────────────────────────────────────────────

TOKEN = re.compile(r"\s*(\d+(?:\.\d+)?|[π√⊕()+\-*/^²³°]|[a-zA-Z])")


class _Parser:
    def __init__(self, text, env):
        self.t, self.i, self.env = [], 0, env
        pos = 0
        text = text.rstrip()
        while pos < len(text):
            m = TOKEN.match(text, pos)
            if not m:
                raise ValueError(text)
            self.t.append(m.group(1))
            pos = m.end()

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        self.i += 1
        return self.t[self.i - 1]

    def expr(self):
        v = self.term()
        while self.peek() in ("+", "-", "⊕"):
            op = self.take()
            v = v - self.term() if op == "-" else v + self.term()
        return v

    def term(self):
        v = self.unary()
        while True:
            p = self.peek()
            if p in ("*", "/"):
                self.take()
                w = self.unary()
                v = v * w if p == "*" else v / w
            elif p is not None and (p in ("π", "√", "(") or p in self.env):
                v *= self.unary()
            else:
                return v

    def unary(self):
        if self.peek() == "-":
            self.take()
            return -self.unary()
        if self.peek() == "+":
            self.take()
            return self.unary()
        v = self.atom()
        while self.peek() in ("^", "²", "³", "°"):
            p = self.take()
            if p == "^":
                v = v ** self.unary()
            elif p != "°":
                v = v ** (2 if p == "²" else 3)
            if abs(v) > 1e12:
                raise ValueError("too large")
        return v

    def atom(self):
        p = self.take() if self.peek() is not None else None
        if p is None:
            raise ValueError("unexpected end")
        if p[0].isdigit():
            return float(p)
        if p == "π":
            return math.pi
        if p == "√":
            return math.sqrt(self.atom())
        if p == "(":
            v = self.expr()
            if self.peek() == ")":
                self.take()
            return v
        return self.env[p]


def evaluate(text, env=None):
    """Value of a complete expression, or None."""
    try:
        p = _Parser(text, env or {})
        v = p.expr()
        return float(v) if p.i == len(p.t) and isinstance(v, float) else None
    except (ValueError, KeyError, ZeroDivisionError, OverflowError, TypeError, RecursionError):
        return None


def find_values(text, env=None):
    """All maximal expressions in a sentence, left to right, as (value, string)."""
    env = env or {}

    def word(m):
        return m.group() if env and set(m.group()) <= set(env) else " ; "

    s = re.sub(r"[a-zA-Z]+", word, text)
    out = []
    for chunk in re.split(r"[^0-9a-zA-Zπ√⊕()+\-*/^²³°. ]+", s):
        chunk = re.sub(r"\.(?!\d)", " ", chunk)
        pos = 0
        while pos < len(chunk):
            start = re.compile(r"[0-9π√(\-" + "".join(env) + "]").search(chunk, pos)
            if not start:
                break
            pos = start.start()
            best = None
            for end in range(len(chunk), pos, -1):          # longest parsable piece
                piece = chunk[pos:end].strip()
                val = evaluate(piece, env)
                if val is not None:
                    best = (val, piece, end)
                    break
            if best:
                out.append(best[:2])
                pos = best[2]
            else:
                pos += 1
    return out


def close(a, b, tol=REL_TOL, abs_tol=1e-6):
    if a is None or b is None:
        return False
    return abs(a - b) <= max(tol * abs(b), abs_tol)


# ─────────────────────────────────────────────────────────────
# 4. MATCHERS, ONE PER GOLD TYPE
# ─────────────────────────────────────────────────────────────

ABSTAIN = re.compile(nfd(
    r"can(?:not|'t|’t) be (?:uniquely )?(?:determined|found|calculated)|"
    r"not (?:be )?determin|insufficient|not enough (?:information|data)|no (?:such|valid)|"
    r"no [\w\s]{1,20}?(?:satisfies|exists)|does not exist|is not defined|(?:is|are) needed to determine|"
    r"(?:নির্ণয়|নির্ণয়|নির্দিষ্ট) করা (?:যায়|যায়|সম্ভব) না|(?:নির্ণয়|নির্ণয়) সম্ভব নয়|অসংগত|পর্যাপ্ত নয়"),
    re.IGNORECASE)

HEDGE = re.compile(
    r"\([^()]*(?:\([^()]*\)[^()]*)*?(?<![a-z])(?:if|assum\w*|using|intended|inconsistent|যদি|ধরে)"
    r"(?![a-z])(?:[^()]|\([^()]*\))*\)", re.IGNORECASE)


def abstains(pred):
    """True if the answer refuses BEFORE giving any number."""
    m = ABSTAIN.search(pred)
    return bool(m) and not re.search(r"(?<![A-Za-z∠△])\d", pred[:m.start()])


def drop_asides(pred):
    s = HEDGE.sub(" ", pred)
    s = re.sub(r"π\s*[=≈]\s*(?:\(\(22\)/\(7\)\)|22\s*/\s*7|3\.14\d*)", " ", s)
    return s


def variables(gold):
    """Variable letters of an expression such as '90 - x/2' or '1/2 bh'."""
    words = re.findall(r"[a-zA-Z]+", gold)
    if not words or any(len(w) > 2 for w in words) or not re.search(r"\d", gold):
        return []
    letters = sorted(set("".join(words)))
    return letters if all(c.islower() for c in letters) else []


def split_top(s):
    """Split on commas that are not inside brackets."""
    parts, depth, cur = [], 0, ""
    for c in s:
        depth += c == "("
        depth -= c == ")"
        if c == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += c
    return parts + [cur]


CONNECTIVE = re.compile(nfd(r"[\s,;.()]*(?:(?:and|or|এবং|অথবা|বা|ও)(?![a-z\u0980-\u09FF])[\s,;(]*)?"),
                        re.IGNORECASE)


def joined(s, spans):
    """How many of the leading spans are one list: only commas, and/or, এবং/বা between
    them. 'A = (7,0) and B = (0,35)' is two named answers, not a list."""
    n = 1
    while n < len(spans) and CONNECTIVE.fullmatch(s[spans[n - 1][1]:spans[n][0]]):
        n += 1
    return n


def tuple_spans(s):
    """(start, end, parts) of every bracketed group with exactly two values."""
    found, stack = [], []
    for i, c in enumerate(s):
        if c == "(":
            stack.append(i)
        elif c == ")" and stack:
            j = stack.pop()
            parts = split_top(s[j + 1:i])
            if len(parts) == 2:
                found.append((j, i + 1, parts))
    return sorted(found)


def tuples(s):
    """Every bracketed group that holds exactly two comma-separated values."""
    return [parts for _, _, parts in tuple_spans(s)]


def match_coordinate(pred, gold_parts):
    """The first point decides; points listed with it ('(4,2) or (3,1)') must agree."""
    gv = [evaluate(x) for x in gold_parts]
    found = []
    for start, end, parts in tuple_spans(pred):
        pv = [evaluate(x) for x in parts]
        if None in pv:
            continue
        for k, x in enumerate(parts):                      # 135° vs 3π/4
            if "°" in x and "π" in gold_parts[k]:
                pv[k] = math.radians(pv[k])
        found.append((start, end, pv))
    if not found:
        return False
    return all(close(p, g) for _, _, pv in found[:joined(pred, found)] for p, g in zip(pv, gv))


def line_coeffs(eq):
    """(A, B, C) of Ax + By + C = 0, scaled; None if not a linear x/y equation."""
    if eq.count("=") != 1:
        return None
    lhs, rhs = (x.strip(" .") for x in eq.split("="))

    def f(x, y):
        a, b = evaluate(lhs, {"x": x, "y": y}), evaluate(rhs, {"x": x, "y": y})
        return None if a is None or b is None else a - b

    vals = [f(0.0, 0.0), f(1.0, 0.0), f(0.0, 1.0), f(2.0, 3.0)]
    if None in vals:
        return None
    c, a, b = vals[0], vals[1] - vals[0], vals[2] - vals[0]
    if (a == 0 and b == 0) or not math.isclose(2 * a + 3 * b + c, vals[3], abs_tol=1e-7):
        return None
    norm = math.copysign(math.sqrt(a * a + b * b), a if abs(a) > 1e-9 else b)
    return a / norm, b / norm, c / norm


def match_line(pred, gold_coeffs):
    """The first equation decides; equations listed with it ('y = x or y = -x') must agree."""
    found = []
    for m in re.finditer(r"[0-9xyπ√⊕±()+\-*/^.= ]+", pred):
        if re.search(r"[0-9xyπ)²³]\|[a-zA-Z]", pred[:m.end()][-1:] + "|" + pred[m.end():][:1]) or re.search(
                r"[a-zA-Z]\|[a-z0-9]", pred[:m.start()][-1:] + "|" + m.group()[:1]):
            continue                                        # piece of 'x = 2k + 1'
        lines = []
        for eq in signs(m.group().strip(" .")):
            lines.append(line_coeffs(eq) or line_coeffs(re.sub(r"^[(\s]+|[()\s]+$", "", eq)))
        if all(lines):
            found.append((m.start(), m.end(), lines))
    if not found:
        return False
    return all(abs(g - p) < 1e-4 for _, _, lines in found[:joined(pred, found)]
               for line in lines for g, p in zip(gold_coeffs, line))


def assignments(s):
    """'sin A = 4/5, cosec A = 5/4' -> {('sin','A'): .8, ('csc','A'): 1.25}"""
    out = {}
    pat = r"(sin|cosec|csc|cos|tan|cot|sec)\s*\(?\s*([A-Zθα])\)?\s*=\s*([0-9π√()/.\- ]+)"
    for fn, ang, val in re.findall(pat, s):
        v = evaluate(val.strip(" .-"))
        if v is not None:
            out[("csc" if fn == "cosec" else fn, ang)] = v
    return out


# Bangla <-> English names of shapes, points and other answers given in words.
# The list is data (glossary.csv next to this file), not code: add a row to
# support a new term. Each row is one concept and belongs to a group (triangle,
# centre, ...). An answer must name the gold's concepts, in either language, and
# no other concept of the same group; it must not negate them ("not a centroid").
# Rows of the group "quantity" (perimeter, adjacent side, ...) are never answers: they
# are used to read the part of a several-part answer that the question asks for.
GLOSSARY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "glossary.csv")
_MARK = "\u2063"                                # stands for a named concept
NEGATED = re.compile(nfd(
    rf"(?<![a-z])(?:not|no|never|non)(?![a-z])[\s-]+(?:(?:a|an|the|its|exactly)\s+)*{_MARK}"
    rf"|{_MARK}\s*(?:নয়|নহে|না)(?![\u0980-\u09FF])"), re.IGNORECASE)


def _load_glossary(path=GLOSSARY_FILE):
    forms, group = [], {}                        # (pattern, concept id), longest first
    with open(path, encoding="utf-8-sig") as f:
        for cid, row in enumerate(csv.DictReader(f)):
            group[cid] = row["group"].strip()
            for term in [row["bangla"]] + row["english"].split("|"):
                term = nfd(term.strip().lower())
                if not term:
                    continue
                body = r"[\s-]+".join(map(re.escape, re.split(r"[\s-]+", term)))
                if re.search(r"[a-z]", term):    # English: whole word, plural allowed
                    pat = rf"(?<![a-z]){body}(?:s|es)?(?![a-z])"
                else:                            # Bangla: may carry a suffix (ত্রিভুজটি)
                    pat = rf"(?<![\u0980-\u09FF]){body}"
                forms.append((len(term), re.compile(pat), cid))
    return [(p, c) for _, p, c in sorted(forms, key=lambda x: -x[0])], group


_FORMS, GLOSSARY_GROUP = _load_glossary()
GLOSSARY = [(p, c) for p, c in _FORMS if GLOSSARY_GROUP[c] != "quantity"]
QUANTITY = [(p, c) for p, c in _FORMS if GLOSSARY_GROUP[c] == "quantity"]


def quantities_in(s):
    """Ids of the quantities named in s, in order; the longest wording wins."""
    low, found = nfd(str(s or "")).lower(), {}
    for pat, cid in QUANTITY:
        for m in pat.finditer(low):
            found[cid] = min(found.get(cid, m.start()), m.start())
        low = pat.sub(lambda m: " " * len(m.group()), low)
    return sorted(found, key=found.get)


def concepts_in(s):
    """Concepts named in s, longest wording first ('line segment' is not 'line'),
    and s with each named concept replaced by a marker."""
    low, found = nfd(s).lower(), set()
    for pat, cid in GLOSSARY:
        if pat.search(low):
            found.add(cid)
            low = pat.sub(f" {_MARK} ", low)
    return found, low


def match_terms(pred, gold):
    """True/False when the gold is a glossary term, None otherwise."""
    want, _ = concepts_in(gold)
    if not want:
        return None
    got, marked = concepts_in(HEDGE.sub(" ", pred))   # not '(or X if ...)' asides
    groups = {GLOSSARY_GROUP[c] for c in want}
    rivals = {c for c in got - want if GLOSSARY_GROUP[c] in groups}
    return want <= got and not rivals and not NEGATED.search(marked)


def canon_angles(s):
    """∠CAB == ∠BAC (same vertex), and a sum is order independent."""
    s = re.sub(r"∠\s*([A-Z])([A-Z])([A-Z])",
               lambda m: "∠" + min(m[1], m[3]) + m[2] + max(m[1], m[3]), s)
    return re.sub(r"[\s.।]", "", s)


IS = re.compile(nfd(r"\b(?:is|are)\b|(?:হলো|হল|হচ্ছে)(?![\u0980-\u09FF])"))
ASIDE = re.compile(nfd(r",|;|\b(?:because|since|as|where|when|if)\b|যেহেতু|কারণ|যেখানে|যদি"))


def stated_label(pred, gold):
    """The one side/point an answer names, letters sorted ('CB' -> 'BC'), else None.

    'The projection of AC onto DB is DC' names DC. 'p and q', 'r (or q)' and
    formulas such as 'q/p' or 'AB - AC = BD' do not name a single label.
    Only labels of the gold's kind are read: XY, X or x."""
    kind = "[A-Z]{%d}" % len(gold) if gold.isupper() else "[b-z]"

    def labels(text):
        found = re.findall(rf"(?<![A-Za-z∠△Δ′]){kind}(?![A-Za-z′])", text)
        return {"".join(sorted(x)) for x in found}

    s = re.sub(r"<\|.*?\|>|</?answer>|'s\b", " ", pred)
    s = re.sub(rf"^[\s(]*({kind})[\s)]*$", r"\1", s)
    asides = re.findall(nfd(r"\(\s*(?:or|বা|অথবা)(?![\w\u0980-\u09FF])([^()]*)\)"), s)
    bare = re.sub(r"\([^()]*\)", " ", re.sub(r"\([^()]*\)", " ", s))
    if not labels(bare) and len(s) <= 60:                   # only written in brackets
        bare = s
    s = bare
    if len(s) > 250 or s.rstrip().endswith(":") and len(labels(s)) != 1 or re.search(
            r"[=+*/√^⊥∥]|\s-\s|\b(?:half|twice|not|cannot)\b", s, re.IGNORECASE):
        return None
    first = next((x for x in re.split(r"(?<=[a-z\u0980-\u09FF])[.।]\s", s) if labels(x)), "")
    parts = IS.split(first)
    named = labels(first)
    if len(parts) > 1:
        subject = re.sub(r"\b(?:the|line|segment|side|point|centroid)\b", " ", parts[0], flags=re.IGNORECASE)
        if re.fullmatch(rf"\W*{kind}\W*", subject):         # 'EF is the hypotenuse'
            named = labels(subject)
        else:
            for part in parts[1:]:                          # 'the hypotenuse is EF'
                if len(labels(part)) > 1 and not re.search(
                        nfd(r"\b(?:and|or)\b|এবং|ও\s|বা\s"), part):
                    part = ASIDE.split(part.strip(" ,"))[0]
                if labels(part):
                    named = labels(part)
                    break
    for aside in asides:
        named |= labels(aside)
    return named.pop() if len(named) == 1 else None


def match_text(pred, gold):
    g = re.sub(r"[\s.।]", "", gold)
    if not g:
        return False
    if "∠" in gold:
        want = sorted(canon_angles(gold).split("+"))
        return any(sorted(seg.split("+")) == want for seg in re.split(r"[=,;()]", canon_angles(pred)))
    if re.fullmatch(r"[A-Za-z]{1,3}", g):                    # label: SR, EF, p
        return stated_label(pred, g) == "".join(sorted(g))
    flat = re.sub(r"[\s.।;]", "", pred).replace("²", "^2").replace("³", "^3")
    g = g.replace("²", "^2").replace("³", "^3")
    if g in flat:
        return True
    if g.count("=") == 1 and flat.count("=") == 1:           # same terms, other order
        def terms(eq):
            return [sorted(re.findall(r"[+-]?[^+-]+", "+" + side if side[:1] != "-" else side))
                    for side in eq.split("=")]
        return terms(g) == terms(flat)
    return False


# ─────────────────────────────────────────────────────────────
# 5. SAME ANSWER, WRITTEN IN ANOTHER FORM
#
# Only consulted when match_by_type() says no. Every rule needs the WHOLE answer
# to be equivalent: an extra, missing or swapped value is still wrong.
# ─────────────────────────────────────────────────────────────

VULGAR = {"½": "1/2", "⅓": "1/3", "⅔": "2/3", "¼": "1/4", "¾": "3/4"}
SPLIT_WORDS = re.compile(nfd(r";|\band\b|\bor\b|(?<!\S)(?:এবং|অথবা|বা|ও)(?!\S)"))
LABEL = r"(?:[a-zA-Zθαβ]|∠\s*[A-Z]{1,3})"

def prepare(s):
    """clean() plus the notations only this section needs. No ';' is left."""
    s = re.sub(r"<\|.*?\|>|</?answer>", " ", str(s))
    s = re.sub(r"\\pm(?![a-zA-Z])", "±", s)
    s = re.sub(r"\\(?:[bB]ig+[lr]?|overline)(?![a-zA-Z])", " ", s)
    # a side condition such as ', for m ≠ 0' is not part of the answer
    s = re.sub(r"[,.]?\s*(?:\\\))?[,.]?\s*(?:for|where|provided(?: that)?|if)\s*(?:\\\(|\$)?\s*"
               r"\w+\s*(?:\\neq?(?![a-zA-Z])|≠)\s*\w+", " ", s)
    for char, plain in VULGAR.items():
        s = s.replace(char, " " + plain)
    s = s.replace("⁴", "^4").replace("⁻¹", "^-1")
    s = re.sub(r"\\?arc(sin|cos|tan)", r"\1^-1 ", s)
    # slope m, not metres: 'm = 2', 'm(x - 1)', 'a/m', '\\frac{a}{m}'
    s = re.sub(r"(?<![a-zA-Z0-9\\])m(?=\s*=|\()|(?<=[a-z]/)m(?![a-zA-Z])|(?<=[a-z]\}\{)m(?=\})", "M", s)
    s = re.sub(r"x(?:₁|_\{?1\}?)(?=\s*\))", "u", s)             # y - y₁ = m(x - x₁)
    s = re.sub(r"(?<=-)(\s*)y(?:₁|_\{?1\}?)(?=\s*=)", r"\1w", s)
    s = clean(re.sub(r"[’']|\^\s*\{?\s*\\prime\s*\}?", "′", s))
    return re.sub(r"\s+", " ", drop_asides(s.replace(";", " "))).strip(" .।")


def signs(s):
    """'±7' -> ['+7', '-7']"""
    return [s.replace("±", "+"), s.replace("±", "-")] if "±" in s else [s]


def items(s):
    """Split on commas outside brackets, 'and', 'or', এবং, অথবা, বা, ও."""
    return [x.strip(" .।:") for part in SPLIT_WORDS.split(s)
            for x in split_top(part) if x.strip(" .।:")]


def after_verb(s):
    """'The eccentricity of the ellipse is 3/5' -> '3/5'"""
    return re.sub(r"^.*\b(?:is|are|be)\b(?:\s+(?:either|approximately))?", "", s).strip(" :")


def labelled_values(s):
    """'a = 2 or a = -3' -> [('a', 2.0), ('a', -3.0)]; None if anything is left over."""
    out = []
    for item in items(s):
        m = re.fullmatch(rf"(?:({LABEL})\s*(_?\s*\d|[₀-₉])?\s*=)?\s*([^=]+)", item)
        if not m:
            return None
        label = re.sub(r"[\s_]", "", (m[1] or "") + (m[2] or ""))
        for x in signs(m[3]):
            v = evaluate(x.strip())
            if v is None:
                return None
            out.append((label, v))
    return out


def same_values(got, want):
    """Equal as sets, in either order."""
    near = lambda a, b: close(a, b, abs_tol=1e-3)
    return (all(any(near(a, b) for b in want) for a in got)
            and all(any(near(a, b) for a in got) for b in want))


def match_values(p, g):
    """Gold '30, 60', '±7', 'e = 3/5', 'x = 2, 1' or '∠A = 30, ∠C = 60'."""
    want = labelled_values(g)
    if not want:
        return False
    if len(items(g)) == 1 and want[0][0].lower() in ("x", "y"):
        return False                                        # 'x = 3' is a line
    got = labelled_values(p) or labelled_values(after_verb(p))
    if not got:
        return False
    wl, gl = [l for l, _ in want], [l for l, _ in got]
    wv, gv = [v for _, v in want], [v for _, v in got]
    if len(set(wl)) > 1 and all(wl):                        # each name has its own value
        named = dict(got)
        return len(got) == len(want) and all(
            l in named and close(named[l], v, abs_tol=1e-3) for l, v in want)
    if len(set(wl)) == 1 and wl[0] and set(gl) - {""} - set(wl):
        return False                                        # value of another quantity
    if len(gl) > 1 and len(set(gl)) == len(gl) and all(gl):  # x1 = 7, x2 = 1, x3 = 3
        return len(gv) == len(wv) and all(close(a, b, abs_tol=1e-3) for a, b in zip(gv, wv))
    if len(wv) > 1 and "π" in p and "π" not in g:
        return same_values(gv, wv) or same_values([math.degrees(v) for v in gv], wv)
    return same_values(gv, wv)


def points(s):
    """Every coordinate pair in the text, with ± expanded; None if one is unreadable."""
    out = []
    for parts in tuples(s):
        for pair in signs("|".join(parts)):
            v = [evaluate(x) for x in pair.split("|")]
            if None in v:
                return None
            out.append(v)
    return out


def match_points(p, g):
    """Gold '(±5, 0)', '(0,6), (0,-6)' or 'B(0,35)'."""
    want, got = points(g), points(p)
    if not want or not got:
        return False
    same = lambda a, b: all(close(x, y, abs_tol=1e-3) for x, y in zip(a, b))
    return (all(any(same(a, b) for b in want) for a in got)
            and all(any(same(a, b) for a in got) for b in want))


def single_value(text, angle):
    """Value of '2:5 (or 0.4)' or '30° or π/6': all forms given must agree."""
    values = []
    for form in re.split(r"[≈()]?\s*\b(?:or|approximately|approx)\b\.?|≈", text):
        form = form.strip(" ,.")
        if form.count("(") != form.count(")"):
            form = form.strip("()").strip()
        if not form:
            continue
        radians = "π" in form or "radian" in form
        form = re.sub(r"\b(?:in\s+)?radians?\b", "", form).strip()
        m = re.fullmatch(r"([0-9./ ]+):([0-9./ ]+)", form)
        if m:
            a, b = evaluate(m[1]), evaluate(m[2])
            v = a / b if a is not None and b else None
        else:
            v = evaluate(form)
        if v is None:
            return None
        values.append(math.degrees(v) if angle and radians else v)
    return values[0] if values and all(close(v, values[0]) for v in values) else None


def match_number_form(p, g):
    """Gold is one number: ratio for a fraction, degrees for radians."""
    target = evaluate(g)
    if target is None:
        return False
    p = p if single_value(p, False) is not None else after_verb(p)
    if close(single_value(p, False), target):
        return True
    if ("°" in p or "π" in p or "radian" in p) and ("π" in p or "radian" in p or "π" in g):
        return close(single_value(p, True), math.degrees(target) if "π" in g else target)
    return False


def segments_as_numbers(s, rng_seed):
    """Replace each segment name by a number; AB and BA get the same one."""
    def number(m):
        rng = random.Random(f"{rng_seed}{''.join(sorted(m.group()))}")
        return f"({rng.uniform(1.1, 3.9):.9f})"
    return re.sub(r"(?<![A-Za-z∠△])[A-Z]{2}(?![A-Za-z])", number, s)


def letter_env(letters, seed):
    rng = random.Random(seed)
    return {c: rng.uniform(1.1, 3.9) for c in sorted(letters)}


TRIAL_SEEDS = range(1, 41)      # test points tried; an undefined one is skipped
TRIALS_NEEDED = 3               # defined test points that must all agree


def variable_letters(s):
    return set(re.findall(r"[a-zA-Z]", segments_as_numbers(s, 0)))


def match_expression(p, g):
    """Gold 'b/√(a²-b²)', '1/2 h(AD + BC)', 'BC/AB', 'AB + BC + AC' or 'BC'."""
    if "=" in g or re.search(r"[θαβ∠:,]|sin|cos|tan|[A-Z]{3}|\u09CD|[\u0980-\u09FF]", g):
        return False
    p = re.sub(r"^\s*(?:sin|cos|tan|cot|sec|csc|cosec)\s*[θαβA-Z]\s*=\s*", "", p)
    letters = variable_letters(g)
    if not letters and not re.search(r"[A-Z]{2}", g) or variable_letters(p) - letters:
        return False
    agreed = 0
    for seed in TRIAL_SEEDS:
        env = letter_env(letters, seed)
        want = evaluate(segments_as_numbers(g, seed), env)
        if want is None:                     # e.g. √(a² - b²) with b > a
            continue
        got = evaluate(segments_as_numbers(p, seed), env)
        if not close(got, want, 1e-6):
            return False
        agreed += 1
        if agreed == TRIALS_NEEDED:
            return True
    return False


def proportion(s):
    """AB : AC = BD : CD in any arrangement -> its two cross products."""
    m = re.fullmatch(r"([A-Z]{2})[:/]([A-Z]{2})=([A-Z]{2})[:/]([A-Z]{2})", re.sub(r"[\s().]", "", s))
    if not m:
        return None
    a, b, c, d = ("".join(sorted(x)) for x in m.groups())
    return frozenset([tuple(sorted((a, d))), tuple(sorted((b, c)))])


def equations(s):
    """All equations in the text, words removed, ± expanded; None if one is unreadable."""
    if re.search(nfd(r"sin|cos|tan|cot|sec|csc|[θ∠]|\bnot\b|নয়"), s):
        return None
    out = []
    for item in items(s):
        if "=" not in item:
            if re.search(r"\d", item):
                return None
            continue
        words = r"[A-Za-z]{3,}|\b(?:is|are|of|to)\b|[\u0980-\u09FF]+|:"
        item = [x for x in re.split(words, item) if "=" in x][-1].strip(" .।")
        if item.count("=") != 1:
            return None
        out += signs(item)
    return out


def same_equation(a, b):
    """True if (lhs - rhs) of the two equations differ by a constant factor."""
    if len({c.lower() for c in variable_letters(b)}) == len(variable_letters(b)):
        fold = lambda s: re.sub(r"[A-Za-z]+", lambda m: m.group().lower(), s)
    else:
        fold = str                                          # X and x are different here
    factors = []
    for seed in TRIAL_SEEDS:
        a1, b1 = (fold(segments_as_numbers(x, seed)) for x in (a, b))
        letters = set(re.findall(r"[a-zA-Z]", b1))
        if set(re.findall(r"[a-zA-Z]", a1)) - letters:
            return False
        env = letter_env(letters, seed)
        sides = [evaluate(x.strip(), env) for eq in (a1, b1) for x in eq.split("=")]
        if None in sides[2:]:                # gold undefined at this point: try another
            continue
        if None in sides[:2]:
            return False
        da, db = sides[0] - sides[1], sides[2] - sides[3]
        if abs(db) < 1e-9:
            continue
        if abs(da) < 1e-9:
            return False
        factors.append(da / db)
        if len(factors) == 5:
            break
    return len(factors) >= TRIALS_NEEDED and all(
        math.isclose(f, factors[0], rel_tol=1e-6) for f in factors)


def match_equations(p, g):
    """Gold is one or more equations; order and arrangement do not matter."""
    want, got = equations(g), equations(p)
    if not want or not got:
        return False
    return (all(any(same_equation(a, b) for b in want) for a in got)
            and all(any(same_equation(a, b) for a in got) for b in want))


def trig_text(s):
    """'csc(θ)' and 'cosec θ' -> 'cosecθ'; 'tan^-1(40/9)' -> 'arctan40/9'"""
    s = re.sub(r"[\s()]", "", s)
    s = re.sub(r"(sin|cos|tan)\^-1", r"arc\1", s)
    return re.sub(r"(?<!se)csc", "cosec", s)


def match_other_form(pred, gold):
    pred, gold = str(pred).strip(), str(gold).strip()
    if pred in EMPTY or gold in EMPTY or abstains(clean(pred)):
        return False
    p, g = prepare(pred), prepare(gold)
    if not p or not g:
        return False
    if re.search(r"[<>≤≥]|\\[lg]eq?(?![a-zA-Z])", re.sub(r"<\|.*?\|>|</?\w+>", "", pred)):
        return False                                        # a range, not a value
    terms = match_terms(pred, gold)         # raw text: clean() drops 'square' as a unit
    if terms is not None:
        return terms
    if re.search(r"[A-Z]′", g):                              # image point A′
        return set(re.findall(r"[A-Z′]*′[A-Z′]*", p)) == {g}   # AA′ is a segment
    if proportion(g):
        return proportion(p) == proportion(g)
    if re.search(r"∠\s*[A-Z]+\s*=\s*∠", g):
        pairs = lambda s: {frozenset(m) for m in re.findall(
            r"(∠[A-Z]+)=(∠[A-Z]+)", canon_angles(s))}
        return pairs(p) == pairs(g)
    if re.search(r"θ|tan", g) and trig_text(p) == trig_text(g):
        return True
    if tuples(g) and "=" not in g:
        return match_points(p, g)
    return (match_number_form(p, g) or match_values(p, g)
            or match_expression(p, g) or match_equations(p, g))


# ─────────────────────────────────────────────────────────────
# 6. MASTER COMPARISON
# ─────────────────────────────────────────────────────────────

def normalise(text):
    return re.sub(r"[\s;.।,*]|\((?:\s|;)*\)", "", clean(text)).lower()


def answers_match(pred, gold, question=None):
    """True if the extracted answer `pred` is equivalent to `gold`. The question, when
    known, only tells which part of the answer to read; it never adds a value."""
    pred = drop_asked(str(pred), str(gold), question)
    return match_by_type(pred, gold, question) or match_other_form(pred, gold)


def drop_asked(pred, gold, question):
    """'AB - AC = BD' -> 'BD' for a label gold when the question asks for AB - AC."""
    if not question or not re.fullmatch(r"\s*[A-Za-z]{1,3}\s*", gold):
        return pred
    text = clean(pred)
    m = re.match(r"([^=]*[A-Za-z)]\s*[-+*/][^=]*)=([^=]*)$", text)
    flat = lambda s: re.sub(r"[\s().]", "", clean(s))
    return m[2] if m and flat(m[1]) in flat(question) else pred


# The value an answer states: in '... is X' / '... হলো X' only X counts, so numbers in
# the conditions before it (P(3,0), x = 1, 0° ≤ θ ≤ 90°) are not read as the answer.
VERB = re.compile(nfd(r"\b(?:is|are|equals)\b|(?:হলো|হল|হবে|হচ্ছে)(?![\u0980-\u09FF])"))
TAIL_CONDITION = re.compile(nfd(r"\s(?:for|if|when|assuming|provided)\b|যদি"))
AFTERTHOUGHT = re.compile(nfd(r",?\s*\b(?:which|since|because|where)\b|যেহেতু|কারণ|যেখানে"
                              r"|\.\s+(?=[A-Z\u0980-\u09FF])|।"))
RESTATED = re.compile(nfd(r"^\s*(?:or\s+)?(?:approx\w*|about|nearly|i\.?e\.?|that is|exactly|≈)(?![a-z])"),
                      re.IGNORECASE)
CONDITION = re.compile(nfd(r"^\W*(?:if|given|for|when|with|where)(?![a-z])|হলে\W*$|যদি"), re.IGNORECASE)
# a letter used as a variable: '3x', '60°n', 'nπ', 'x - 1', 'x/2' (not points A, B or 'm/s')
VARIABLE = re.compile(r"[\d)°π]\s*[a-z](?![A-Za-z])|(?<![A-Za-z’'/])[a-z](?:\s*[+^*/π√(]|\s*-(?![A-Za-z\u0980-\u09FF]))"
                      r"|[-+*]\s*[a-z](?![A-Za-z])|(?<![;\s])/\s*[a-z](?![A-Za-z])")
PART_SPLIT = re.compile(nfd(r"(?<![a-z])(?:and|or)(?![a-z])|(?<!\S)(?:এবং|অথবা|বা|ও)(?!\S)"), re.IGNORECASE)
RATIO = re.compile(r"\s*([\d.√π/()]+)\s*:\s*([\d.√π/()]+)\s*")


def _outside(s, i):
    return s[:i].count("(") == s[:i].count(")")


def _cut(s, conditions=False):
    """Text before the first afterthought (and, after a verb, condition) outside
    brackets: 'is 0 for t ≠ 0, 1' -> 'is 0'."""
    cuts = [m.start() for pat in ([AFTERTHOUGHT, TAIL_CONDITION] if conditions else [AFTERTHOUGHT])
            for m in pat.finditer(s) if _outside(s, m.start())]
    return s[:min(cuts)] if cuts else s


# an 'or' bracket that gives a value of its own: '(or -√3)', '(or θ = 85°)'
ALTERNATIVE = re.compile(nfd(r"(?:or|বা|অথবা)(?![a-z\u0980-\u09FF])[\s,]*((?:[^\W\d]{1,3}\s*=\s*)?[-+±(]*\s*[√π\d].*)"),
                         re.IGNORECASE | re.DOTALL)
AXIS = re.compile(nfd(r"(?<![a-z])([xy])\s*-?\s*(?:axis|intercept|অক্ষ|ছেদ)"), re.IGNORECASE)

# unit -> (kind, size). 'X km, or Y m' is one answer when the two lengths are equal.
UNIT_SIZE = {"mm": ("length", .001), "cm": ("length", .01), "m": ("length", 1), "km": ("length", 1000),
             "g": ("mass", 1), "kg": ("mass", 1000), "m/s": ("speed", 1), "km/h": ("speed", 1 / 3.6)}
UNIT_NAME = [(r"km\s*/\s*h(?:r|our)?|kmph", "km/h"), (r"m\s*/\s*s(?:ec)?", "m/s"),
             (r"kilomet(?:er|re)s?|km|কিলোমিটার|কি\s*\.?\s*মি\s*\.?", "km"),
             (r"centimet(?:er|re)s?|cm|সেন্টিমিটার|সে\s*\.?\s*মি\s*\.?", "cm"),
             (r"millimet(?:er|re)s?|mm|মিলিমিটার", "mm"), (r"met(?:er|re)s?|m|মিটার|মি\s*\.", "m"),
             (r"kilograms?|kg|কেজি|কিলোগ্রাম", "kg"), (r"grams?|g|গ্রাম", "g")]
_QUANTITY = (r"([\d√π(][\d.√π()/*+⊕ -]*?)\s*(" + "|".join(p for p, _ in UNIT_NAME)
             + r")(?![a-z\u0980-\u09FF/^²³])")
CONVERSION = re.compile(nfd(
    _QUANTITY + r"(?:\s+(?:high|long|tall|wide|deep))?[\s,]*(\(?)\s*(?:or|বা|অথবা)(?![a-z\u0980-\u09FF])"
    r"[\s,]*(?:approximately|about|≈)?\s*" + _QUANTITY + r"\s*(\)?)"), re.IGNORECASE)


def mark_conversions(pred):
    """'0.9991 km, or 999.1 m' -> '0.9991 km (converted 999.1 )' when the two are equal."""
    def size(number, unit):
        name = next(n for p, n in UNIT_NAME if re.fullmatch(nfd(p), unit, re.IGNORECASE))
        kind, factor = UNIT_SIZE[name]
        value = evaluate(number.strip())
        return kind, name, None if value is None else value * factor

    def mark(m):
        (kind, a, x), (kind2, b, y) = size(m[1], m[2]), size(m[4], m[5])
        if kind != kind2 or a == b or x is None or not close(x, y):
            return m.group()
        return f"{m[1]} {m[2]} (converted {m[4]} )" + (m[6] if not m[3] else "")
    text = clean(pred, keep_units=True)
    new = CONVERSION.sub(mark, text)
    return pred if new == text else new


SENTENCE_END = re.compile(r"\.\s+(?=[A-Z\u0980-\u09FF])|।")


def stated_part(p):
    """Each sentence's stated value as 'subject: value', so the numbers in a subject
    such as 'The distance between P(3,0) and Q(0,3) is 3√2' are not read."""
    out, start = [], 0
    ends = [m for m in SENTENCE_END.finditer(p) if _outside(p, m.start())]
    for sentence in [p[a:b] for a, b in zip([0] + [m.end() for m in ends],
                                             [m.start() for m in ends] + [len(p)])]:
        stated = None
        for m in VERB.finditer(sentence):
            if not _outside(sentence, m.start()):
                continue
            tail = _cut(sentence[m.end():], conditions=True)
            if find_values(tail):
                subject = re.sub(nfd(r"[^A-Za-z\u0980-\u09FF\s]|(?<![A-Za-z])(?:and|or)(?![A-Za-z])|"
                                     r"(?<!\S)(?:এবং|অথবা|বা|ও)(?!\S)"), " ", sentence[:m.start()])
                subject = re.sub(r"\s+", " ", subject).strip()
                stated = f"{subject}: {tail}" if subject else tail
                break
        if stated is None:
            head = _cut(sentence)
            stated = head if find_values(head) else None
        if stated:
            out.append(stated.strip())
    return ", ".join(out) if out else p


def _replace_asides(s, fn):
    """Replace each bracket that follows a space (or °, ')') and starts with a word, nested
    brackets included: 'p = 6/13 (or p = -(6/13) if ...)' -> fn(inner)."""
    out, i = [], 0
    while i < len(s):
        if s[i] == "(" and (i == 0 or s[i - 1].isspace() or s[i - 1] in "°),") and re.match(
                r"\(\s*[A-Za-z\u0980-\u09FF≈]", s[i:]):
            depth, j = 0, i
            while j < len(s):
                depth += (s[j] == "(") - (s[j] == ")")
                if depth == 0:
                    break
                j += 1
            out.append(fn(s[i + 1:j]))
            i = j + 1
            continue
        out.append(s[i])
        i += 1
    return "".join(out)


def answer_parts(s, question=None):
    """[(label, values)] for each top-level part of an answer that states a number.

    Parts are split on commas, and/or, এবং/অথবা/বা/ও outside brackets; '±' makes two.
    A part's label is the name before '=', ':' or 'is', a name in brackets after the
    value ('(arc length)'), or the words around the number ('পরিসীমা 48'); a part
    with no name takes the previous one ('θ = π/6, 5π/6'). Skipped: restatements
    ('approximately 299.8'), conditions ('… দেওয়া হলে', 'for an acute angle') and
    expressions that still hold a variable ('3x - 3', '30° + 60°n'). `values` holds
    every reading of the part: first and last number ('180 - 105 = 75'), the same
    angle in degrees when written in radians, and a restatement when the main
    value cannot be computed ('180° - tan⁻¹(2/3) (approximately 146.31°)'). A value
    offered in brackets ('√3 (or -√3)') is a further part with the same label."""
    parts = []
    axes = {m[1].lower(): m for m in AXIS.finditer(nfd(str(question or "")))}
    axis_asked = next(iter(axes.values())) if len(axes) == 1 else None
    s = re.sub(r"(?:^|\s)-\s+(?=[^\d\s(][^:=\d]{0,40}:)", ", ", s)   # bullets '- label: value'
    marked = PART_SPLIT.sub(lambda m: "," if _outside(s, m.start()) else m.group(), s)
    for piece in (v for it in split_top(marked) for v in signs(it)):
        names, forms, converted, alternatives = [], [], [], []

        def aside(inner):
            inner = inner.strip()
            if inner.startswith("converted "):
                converted.append(inner)                         # same answer, other unit
                return " "
            other = ALTERNATIVE.fullmatch(inner)
            if other:
                # '(or -√3, depending on ...)' offers -√3; an uncomputable one is skipped
                text = re.split(nfd(r"\s*(?:[,-]\s*(?!(?:or|and)\b|(?:বা|অথবা|এবং)\s)(?!arc|sin|cos|tan|cot|sec|csc)(?=[a-z]{2,}|[\u0980-\u09FF])"
                                    r"|\b(?:if|when|depending)\b)"), other[1], flags=re.IGNORECASE)[0]
                if not re.search(r"sin|cos|tan|cot|sec|csc", text):
                    alternatives.append(text)
            again = re.match(r"(?:or|বা|অথবা|approx\w*|about|≈|i\.?e\.?|exactly)(?![a-z])\W*",
                             inner, re.IGNORECASE)
            if again:
                forms.append(inner[again.end():])               # same answer, other form
            elif not re.search(r"\d", inner):
                names.append(inner.lower())                     # '(arc length)'
            return " "
        piece = _replace_asides(piece, aside)
        if not piece.strip() or RESTATED.match(piece) and parts:
            continue
        m = re.match(nfd(r"\s*([^=≈:]{1,60}?)\s*(?:[=≈:]|\bis\b|(?:হলো|হল|হবে)(?![\u0980-\u09FF]))"), piece)
        label = m[1].strip().lower() if m and not re.search(r"\d", m[1]) else None
        if label is not None:
            value_text = piece[m.end():]                         # 'ঢাল: 0 সমীকরণ: y = 2' -> '0 ...'
        else:
            if CONDITION.search(piece):
                continue
            value_text = re.split(r"[=≈]", piece)[-1]          # '180 - 105 = 75', not '1:2'
            words = re.sub(r"[\d.,;:+\-*/^()=≈°π√⊕±\s]+", " ", piece).strip(" .।")
            if re.search(r"[A-Za-z\u0980-\u09FF]{2,}", words):
                label = words.lower()                           # 'পরিসীমা 48'
        # 'the solution is x + y = 75°': the value of x + y, unless it is a line
        inner_eq = re.fullmatch(r"\s*[A-Za-zα-ω∠][^=≈\d]*=([^=≈]+)", value_text)
        if inner_eq and not re.search(nfd(r"equation|line|সমীকরণ|রেখা"), label or ""):
            value_text = inner_eq[1]
        if VARIABLE.search(value_text):
            continue                                            # an expression, not a number
        ratio = RATIO.fullmatch(value_text)
        if ratio:
            a, b = evaluate(ratio[1]), evaluate(ratio[2])
            values = [a / b] if a is not None and b else []
            exact = bool(values)
        else:
            exact = evaluate(re.sub(r"[;\s]|°$", "", value_text)) is not None
            values = []
            for k, text in enumerate([value_text] + ([] if exact else forms)):
                vals = find_values(text)
                if not vals:
                    continue
                got = [vals[0][0], vals[-1][0]] if k == 0 else [vals[0][0]]
                if "π" in text and "°" not in text:
                    got += [math.degrees(v) for v in got]       # same angle in radians
                values += got
        axis = AXIS.search(label or "") or axis_asked
        pair = tuples(value_text)
        if axis and len(pair) == 1 and re.fullmatch(r"[\s;.]*\(.*\)[\s;.]*", value_text):
            v = evaluate(pair[0]["xy".index(axis[1].lower())])   # y-intercept (0, -3) is -3
            values = [] if v is None else [v]
        values += [v for text in converted for v, _ in find_values(text)[:1]]
        if not values:
            continue
        label = label or (names[0] if names else None) or (parts[-1][0] if parts else None)
        parts.append((label, tuple(values)))
        if exact:                                               # other values offered
            parts += [(label, v) for text in alternatives for _, v in answer_parts(text)]
    return parts


def asked_parts(parts, question):
    """The parts naming a quantity the question asks for, or all parts if none does.
    Q: 'adjacent side?', 'Opposite side: 15, Adjacent side: 8' -> the 8 only."""
    asked = quantities_in(question)
    kept = [(label, v) for label, v in parts if set(quantities_in(label)) & set(asked)]
    return kept if kept and all(quantities_in(label) for label, _ in parts) else parts


def _same(a, b):
    return any(close(x, y, abs_tol=1e-3) for x in a for y in b)


def match_named_list(p, wanted, question):
    """Gold is several numbers and the answer states each one, with or without its name.
    Named quantities must follow the gold's order, which is the question's order."""
    if re.search(nfd(r"[<>≤≥](?!\s*\|)(?<!\|>)|\b(?:not|neither)\b|নয়|নয়"), re.sub(r"<\|.*?\|>", " ", p)):
        return False                                        # a range or a denial
    p = re.sub(r"<\|.*?\|>|</?answer>", " ", p)
    # 'Perimeter: 48 Diagonal: 12√2', '… = 6.28 ; Total area = …', '- The … is 48. - The …'
    p = re.sub(r"\s-\s+(?=[A-Z\u0980-\u09FF])", ". ", " " + p)
    p = re.sub(r"(?<=[\d)π°;])[\s;.]+(?=[A-Z][A-Za-z ]+[:=])|\s*;[\s;]*(?=[a-z][A-Za-z ]+[:=])", ", ", p).strip(" .")
    found = asked_parts(answer_parts(stated_part(p), question), question)
    parts = []
    for label, v in found:                                  # a repeat is not a new value
        if not any(name == label and _same(v, w) for name, w in parts):
            parts.append((label, v))
    if len(parts) != len(wanted):
        return False
    near = lambda v, w: any(close(x, w, abs_tol=1e-3) for x in v)
    names, order = [quantities_in(label) for label, _ in parts], quantities_in(question)
    firsts = [n[0] if n else None for n in names]
    if len(set(firsts)) == len(firsts) and set(firsts) <= set(order):
        ranked = sorted(zip(firsts, parts), key=lambda x: order.index(x[0]))
        return all(near(v, w) for (_, (_, v)), w in zip(ranked, wanted))
    labels = [label for label, _ in parts]
    if None not in labels and len(set(labels)) == len(labels) and not any(firsts):
        return all(near(v, w) for (_, v), w in zip(parts, wanted))      # x₁ = 7, x₂ = 1
    return (all(any(near(v, w) for w in wanted) for _, v in parts)
            and all(any(near(v, w) for _, v in parts) for w in wanted))


def match_by_type(pred, gold, question=None):
    """The matching rule for the type of the gold answer."""
    pred, gold = str(pred).strip(), str(gold).strip()
    if pred in EMPTY or gold in EMPTY:
        return False
    if normalise(pred) and normalise(pred) == normalise(gold):
        return True
    terms = match_terms(pred, gold)         # raw text: clean() drops 'square' as a unit
    if terms is not None:
        return terms

    plain = re.sub("[" + "".join(VULGAR) + "]", lambda m: " " + VULGAR[m.group()], pred)
    p = clean(re.sub(nfd(r"প্রায়|প্রায়"), " approximately ", nfd(mark_conversions(plain))))
    p = re.sub(r"(\d+)\s*°\s*(\d+)\s*['′’]",                  # 22°30′ -> 22.5°
               lambda m: f"{int(m[1]) + int(m[2]) / 60:.6f}°", p)
    g = re.sub(r"\(\s*;?\s*\)", " ", clean(gold)).replace(";", " ").strip(" .।")
    if abstains(p):
        return False
    p = drop_asides(p)

    # number list [30, 60]: same values, any order
    if g.startswith("[") and g.endswith("]"):
        want = sorted(v for v, _ in find_values(g))
        got = sorted(v for v, _ in find_values(p))
        return len(want) == len(got) and all(close(x, y) for x, y in zip(got, want))
    # coordinate
    if g.startswith("(") and g.endswith(")") and len(split_top(g[1:-1])) == 2:
        return match_coordinate(p, split_top(g[1:-1]))
    # several named values
    ga = assignments(g)
    if len(ga) > 1:
        pa = assignments(p)
        return all(k in pa and close(pa[k], v) for k, v in ga.items())
    # line equation
    coeffs = line_coeffs(g)
    if coeffs:
        return match_line(p, coeffs)
    # ratio
    m = re.fullmatch(r"(.+?)\s*:\s*(.+)", g)
    if m:
        a, b = evaluate(m[1]), evaluate(m[2])
        if a is not None and b:
            pr = re.search(r"([0-9.π√()/]+)\s*:\s*([0-9.π√()/]+)", p)
            if pr:
                x, y = evaluate(pr[1].strip(".")), evaluate(pr[2].strip("."))
                return x is not None and bool(y) and close(x / y, a / b)
            return any(close(v, a / b) for v, _ in find_values(p)[:1])
    # expression with variables: compare at test points
    names = variables(g)
    if names:
        for trial in (1.7, 4.3):
            env = {n: trial + 0.9 * k for k, n in enumerate(names)}
            want = evaluate(g, env)
            if want is None:
                break
            vals = find_values(p, env)
            if not any(close(v, want, 1e-6) and set(names) & set(t) for v, t in vals):
                return False
        else:
            return True
    # number
    target = evaluate(g)
    if target is not None:
        # a rounded gold such as 0.66 allows one unit in its last place
        decimals = re.fullmatch(r"-?\d+\.(\d{2,})\b.*", g)
        slack = 1.001 * 10.0 ** -len(decimals[1]) if decimals else 1e-6
        ok = lambda v: close(v, target, abs_tol=slack)
        parts = asked_parts(answer_parts(stated_part(p), question), question)
        if not parts:
            return False
        hit = lambda v: any(ok(x) for x in v)
        distinct = []
        for label, v in parts:                       # '30° or π/6' is one answer
            same = [k for k, (_, w) in enumerate(distinct) if _same(v, w)]
            if same:
                distinct[same[0]] = (distinct[same[0]][0], distinct[same[0]][1] + v)
            else:
                distinct.append((label, v))
        if len(distinct) > 1 and len({label for label, _ in distinct}) == 1:
            # alternatives ('7 and 25', '0° or 45°', 'x = 2 or x = 3'): all must be right
            return all(hit(v) for _, v in distinct)
        # one answer, or named parts (side = .., perimeter = ..): headline or final part
        return any(all(hit(v) for name, v in distinct if name == label)
                   for label in (distinct[0][0], distinct[-1][0]))
    # several numbers: 'Diagonal = 12√2, Perimeter = 48' for '12√2, 48'
    wanted = [evaluate(x) for v in split_top(g) for x in signs(v)]
    is_range = re.search(r"\\[lg]eq?(?![a-zA-Z])", pred)
    if len(wanted) > 1 and None not in wanted and not is_range and match_named_list(p, wanted, question):
        return True
    # words, labels, symbolic relations
    if match_text(p, g):
        return True
    # symbolic equations such as y = kx + 2k - k^3, in any arrangement
    return "=" in g and relations_match(parse_relation(pred), parse_relation(gold))



def exact_match(pred, gold):
    """Strict equality after clean-up (digits, units, spacing, LaTeX)."""
    p = normalise(pred)
    return bool(p) and p == normalise(gold)
