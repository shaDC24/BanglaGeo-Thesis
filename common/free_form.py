"""
Free-form scorer for word_problem and visual_problem answers.

Used by common/extraction.py (live runs and --rescore). MCQ and entailment
scoring do not use this module.

LaTeX is converted with brace matching and maths is evaluated by a small parser
(no eval()). The matching rule follows the TYPE of the gold answer: coordinate,
equation, list, ratio, named values, expression with variables, number, or
label/word. Numeric tolerance is 0.5% (relative).
"""

import math
import re
import unicodedata

from common.answer_match import parse_relation, relations_match

def nfd(text):
    """One Unicode form for Bangla letters such as য় / ড় (two encodings exist)."""
    return unicodedata.normalize("NFD", text)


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
    r"(?:final\s+answer|answer|চূড়ান্ত\s+উত্তর|উত্তর)\s*\**\s*[:：]\s*\**"),
    re.IGNORECASE)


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


def extract_answer(raw):
    """Last 'Answer:' / 'উত্তর:' marker, else last \\boxed{}, else last line."""
    if raw is None or str(raw).strip() in EMPTY:
        return ""
    s = re.sub(r"<think>.*?</think>", "", nfd(str(raw)), flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<think>.*", "", s, flags=re.DOTALL | re.IGNORECASE)   # unclosed
    s = re.sub(r"^.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE)  # close tag only
    marks = list(MARKER.finditer(s))
    if marks:
        ans = _first_block(s[marks[-1].end():])
    elif "\\boxed{" in s:
        i = s.rindex("\\boxed{") + len("\\boxed")
        ans = _braced(s, i)[0]
    else:
        lines = [ln for ln in s.strip().splitlines() if ln.strip(" *$\\[]")]
        ans = lines[-1] if lines else ""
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


def clean(s):
    """LaTeX/Unicode/Bangla-digit clean-up. Units become ';' separators."""
    s = nfd(str(s)).translate(BN_DIGITS)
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
    s = UNIT_RE.sub(" ; ", s)
    s = re.sub(r"(\d)\s+(\d+)/(\d+)", r"\1 ⊕(\2/\3)", s)          # 598 6/7
    s = re.sub(r"(?<![\d(,])(\d{1,3}),(\d{3})(?![\d)])", r"\1\2", s)  # 1,250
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


def tuples(s):
    """Every bracketed group that holds exactly two comma-separated values."""
    found, stack = [], []
    for i, c in enumerate(s):
        if c == "(":
            stack.append(i)
        elif c == ")" and stack:
            j = stack.pop()
            parts = split_top(s[j + 1:i])
            if len(parts) == 2:
                found.append((j, parts))
    return [p for _, p in sorted(found)]


def match_coordinate(pred, gold_parts):
    gv = [evaluate(x) for x in gold_parts]
    for parts in tuples(pred):
        pv = [evaluate(x) for x in parts]
        if None in pv:
            continue
        for k, x in enumerate(parts):                      # 135° vs 3π/4
            if "°" in x and "π" in gold_parts[k]:
                pv[k] = math.radians(pv[k])
        return all(close(p, g) for p, g in zip(pv, gv))     # first tuple decides
    return False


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
    for chunk in re.split(r"[^0-9xyπ√⊕()+\-*/^.= ]+", pred):
        chunk = chunk.strip(" .")
        got = line_coeffs(chunk) or line_coeffs(re.sub(r"^[(\s]+|[()\s]+$", "", chunk))
        if got:                                             # first equation decides
            return all(abs(g - p) < 1e-4 for g, p in zip(gold_coeffs, got))
    return False


def assignments(s):
    """'sin A = 4/5, cosec A = 5/4' -> {('sin','A'): .8, ('csc','A'): 1.25}"""
    out = {}
    pat = r"(sin|cosec|csc|cos|tan|cot|sec)\s*\(?\s*([A-Zθα])\)?\s*=\s*([0-9π√()/.\- ]+)"
    for fn, ang, val in re.findall(pat, s):
        v = evaluate(val.strip(" .-"))
        if v is not None:
            out[("csc" if fn == "cosec" else fn, ang)] = v
    return out


CONCEPTS = [
    ("রম্বস", "rhombus"), ("সামান্তরিক", "parallelogram"), ("আয়তক্ষেত্র", "rectangle"),
    ("বর্গক্ষেত্র", "square"), ("ট্রাপিজিয়াম", "trapezium", "trapezoid"),
    ("সমকোণী", "right triangle", "right-angled", "right angled"),
    ("সমবাহু", "equilateral"), ("সমদ্বিবাহু", "isosceles"), ("বৃত্ত", "circle"),
]


def concepts_in(s):
    low = nfd(s).lower()
    return {i for i, group in enumerate(CONCEPTS) if any(nfd(t) in low for t in group)}


def canon_angles(s):
    """∠CAB == ∠BAC (same vertex), and a sum is order independent."""
    s = re.sub(r"∠\s*([A-Z])([A-Z])([A-Z])",
               lambda m: "∠" + min(m[1], m[3]) + m[2] + max(m[1], m[3]), s)
    return re.sub(r"[\s.।]", "", s)


def match_text(pred, gold):
    g = re.sub(r"[\s.।]", "", gold)
    if not g:
        return False
    gc = concepts_in(gold)
    if gc:
        return concepts_in(pred) == gc
    if "∠" in gold:
        want = sorted(canon_angles(gold).split("+"))
        return any(sorted(seg.split("+")) == want for seg in re.split(r"[=,;()]", canon_angles(pred)))
    if re.fullmatch(r"[A-Za-z]{1,3}", g):                    # label: SR, EF, p
        # the label must be stated as the answer, not just mentioned in passing
        before = r"(?:^\W*|(?:\bis|\blabell?ed|[=:])\W*|[\u0980-\u09FF]\s+)"
        alone = rf"{before}{g}(?![A-Za-z])|(?<![A-Za-z]){g}(?=\W*(?:$|is\b|,|[\u0980-\u09FF]))"
        return bool(re.search(alone, pred))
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
# 5. MASTER COMPARISON
# ─────────────────────────────────────────────────────────────

def normalise(text):
    return re.sub(r"[\s;.।,*]|\((?:\s|;)*\)", "", clean(text)).lower()


def answers_match(pred, gold):
    """True if the extracted answer `pred` is equivalent to `gold`."""
    pred, gold = str(pred).strip(), str(gold).strip()
    if pred in EMPTY or gold in EMPTY:
        return False
    if normalise(pred) and normalise(pred) == normalise(gold):
        return True

    p = clean(pred)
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
        vals = find_values(p)
        if not vals:
            return False
        # a rounded gold such as 0.66 allows one unit in its last place
        decimals = re.fullmatch(r"-?\d+\.(\d{2,})\b.*", g)
        slack = 1.001 * 10.0 ** -len(decimals[1]) if decimals else 1e-6
        # first value = headline answer; last = final part of a multi-part answer
        picks = [vals[0][0]]
        if p.count("(") == p.count(")") and re.search(
                nfd(r"\band\b|total|perimeter|[=≈,]|এবং|পরিসীমা|ক্ষেত্রফল"), p):
            picks.append(vals[-1][0])
        return any(close(v, target, abs_tol=slack) for v in picks)
    # words, labels, symbolic relations
    if match_text(p, g):
        return True
    # symbolic equations such as y = kx + 2k - k^3, in any arrangement
    return "=" in g and relations_match(parse_relation(pred), parse_relation(gold))



def exact_match(pred, gold):
    """Strict equality after clean-up (digits, units, spacing, LaTeX)."""
    p = normalise(pred)
    return bool(p) and p == normalise(gold)
