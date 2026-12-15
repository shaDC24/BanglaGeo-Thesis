"""
Semantic equivalence for free-form (word-problem) answers.

Match order -- first branch that can compare the two values decides:
    1. exact match on a normalized string          (B7)
    2. answer-set membership   e.g. gold "[3, -3]"
    3. coordinate pair         e.g. "(4, 2)"
    4. relation / equation     e.g. "4x + y - 2 = 0"   (B7)
    5. numeric value, with gold-precision-aware tolerance (B14)
    6. bilingual category term e.g. "সমকোণী ত্রিভুজ" == "right-angled triangle"

Anything that reaches the end without a comparable representation is reported
as 'unparseable' rather than 'incorrect', so parser failures never masquerade
as model errors.
"""

import math
import re
import unicodedata
from typing import List, Optional

from sympy import N, simplify
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

# ---------------------------------------------------------------------------
# B13: markdown / LaTeX wrappers
# ---------------------------------------------------------------------------
# Mapped to "^N" rather than "**N": the markdown cleanup below strips "**",
# and convert_xor in TRANSFORMATIONS turns "^" into exponentiation anyway.
_SUPERSCRIPTS = {
    "⁰": "^0", "¹": "^1", "²": "^2", "³": "^3", "⁴": "^4",
    "⁵": "^5", "⁶": "^6", "⁷": "^7", "⁸": "^8", "⁹": "^9",
}
_BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def _strip_wrappers(text: str) -> str:
    """Remove markdown emphasis, code fences and LaTeX decoration.

    Fixes B13: '**42**' and '\\boxed{42}' used to be unparseable, and
    instruction-tuned models bold their final answer constantly.
    """
    t = str(text)
    t = re.sub(r"\\boxed\s*\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\d?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", t)
    t = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", t)
    t = t.replace("\\left", "").replace("\\right", "")
    t = re.sub(r"\$+|\\\(|\\\)|\\\[|\\\]", "", t)
    # "2**3" is exponentiation; "**42**" is markdown bold. Protect the former
    # (rewrite to "^") before deleting the latter.
    t = re.sub(r"(?<=[\w)])\*\*(?=[\w(])", "^", t)
    t = re.sub(r"\*\*|__|`", "", t)          # markdown bold / italics / code
    t = t.replace("\\pi", "pi").replace("\\sqrt", "sqrt").replace("\\times", "*")
    t = t.replace("\\cdot", "*").replace("\\,", " ").replace("\\!", "")
    return t


# ---------------------------------------------------------------------------
# B6: unit stripping with proper boundaries
# ---------------------------------------------------------------------------
# The old version did a bare substring replace, so "or" ate the middle of
# "orthocenter" -> "thocenter", "Origin" -> "igin", and "meter" ate
# "parameter" -> "para". Every unit word is now anchored to a boundary
# appropriate to its script, and the bare "or" splitter is gone entirely
# (multi-valued answers are handled by parse_answer_set instead).
_ASCII_UNITS = [
    "square centimeters", "square centimetres", "square meters", "square metres",
    "cubic centimeters", "cubic meters",
    "sq.cm", "sq. cm", "sq.m", "sq. m", "sq cm", "sq m",
    "centimeters", "centimetres", "centimeter", "centimetre",
    "millimeters", "millimeter", "kilometers", "kilometer",
    "meters", "metres", "meter", "metre",
    "degrees", "degree", "radians", "radian",
    "units", "unit", "approximately", "approx",
    "cm^3", "cm3", "cm^2", "cm2", "m^2", "m^3", "mm", "km", "cm", "m",
]
_BANGLA_UNITS = [
    "বর্গ সে.মি.", "বর্গ সেমি", "বর্গমিটার", "ঘন সে.মি.", "ঘন সেমি", "ঘনমিটার",
    "বর্গ একক", "ঘন একক", "বর্গ মি.", "ঘন মি.", "সে.মি.", "সেমি.", "সেমি",
    "মিটার", "মিলিমিটার", "কিলোমিটার", "বর্গ", "ঘন", "মি.", "ডিগ্রি", "একক", "প্রায়",
]
# unicode unit glyphs -- safe to remove unconditionally
_GLYPH_UNITS = ["cm²", "cm³", "m²", "m³", "°", "৳"]

_BN = r"\u0980-\u09FF"


def _build_unit_patterns():
    pats = []
    for w in sorted(_GLYPH_UNITS, key=len, reverse=True):
        pats.append(re.compile(re.escape(w)))
    for w in sorted(_ASCII_UNITS, key=len, reverse=True):
        pats.append(re.compile(r"(?<![A-Za-z])" + re.escape(w) + r"(?![A-Za-z])",
                               re.IGNORECASE))
    for w in sorted(_BANGLA_UNITS, key=len, reverse=True):
        pats.append(re.compile(rf"(?<![{_BN}])" + re.escape(w) + rf"(?![{_BN}])"))
    return pats


_UNIT_PATTERNS = _build_unit_patterns()


def _strip_units(text: str) -> str:
    t = str(text)
    for pat in _UNIT_PATTERNS:
        t = pat.sub(" ", t)
    return t


def _strip_variable_prefix(text: str) -> str:
    """'x = 5' -> '5', but leaves genuine relations like 'y = kx + 2' alone."""
    match = re.fullmatch(r"\s*[A-Za-zθαβγ]\w*\s*=\s*([^=]+?)\s*", text)
    if match:
        rhs = match.group(1)
        if not re.search(r"[A-Za-z](?!nfty)", re.sub(r"pi|sqrt", "", rhs)):
            return rhs
    return text


def _common_clean(text: str) -> str:
    """Shared cleanup used by BOTH the numeric path and the relation path."""
    t = str(text).strip()
    # Superscripts MUST be mapped before NFKC: NFKC flattens "x²" to "x2",
    # which silently turns a quadratic into a linear term.
    for glyph, repl in _SUPERSCRIPTS.items():
        t = t.replace(glyph, repl)
    t = unicodedata.normalize("NFKC", t)
    t = _strip_wrappers(t)
    t = t.translate(_BANGLA_DIGITS)
    t = _strip_units(t)
    t = t.replace("÷", "/").replace("×", "*").replace("−", "-").replace("–", "-")
    t = re.sub(r"(\d)\s*√\s*(\d+(?:\.\d+)?)", r"\1*sqrt(\2)", t)
    t = re.sub(r"√\s*\(([^()]*)\)", r"sqrt(\1)", t)
    t = re.sub(r"√\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", t)
    t = re.sub(r"√\s*([A-Za-z])", r"sqrt(\1)", t)
    t = t.replace("π", " pi ")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)          # thousands separators
    t = re.sub(r"\(\s*\)", " ", t)          # empty parens left by unit strip, e.g. "(প্রায়)"
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def _preprocess(text: str) -> str:
    """Cleanup for the NUMERIC path (drops '%' and a leading 'x =')."""
    if text is None:
        return ""
    t = _common_clean(text)
    ratio = re.fullmatch(r"\s*([\d.]+)\s*:\s*([\d.]+)\s*", t)
    if ratio:
        return f"({ratio.group(1)})/({ratio.group(2)})"
    t = _strip_variable_prefix(t)
    t = t.replace("%", "/100")
    t = re.sub(r"\s+\.", "", t)
    return t.strip().rstrip(".").strip()


# ---------------------------------------------------------------------------
# B7: exact normalized-string equality
# ---------------------------------------------------------------------------
def normalize_for_exact(text) -> str:
    """Canonical string form. Cosmetic differences (spacing, markdown, Bangla
    digits, unicode composition, trailing period) collapse; content does not."""
    if text is None:
        return ""
    t = _common_clean(text)
    t = re.sub(r"[ \t]+", "", t)
    return t.rstrip(".").casefold()


def exact_match(predicted, gold) -> bool:
    p, g = normalize_for_exact(predicted), normalize_for_exact(gold)
    return bool(p) and p == g


# ---------------------------------------------------------------------------
# numeric / coordinate / set
# ---------------------------------------------------------------------------
def evaluate_to_float(text: str) -> Optional[float]:
    cleaned = _preprocess(text)
    if not cleaned:
        return None
    if re.search(r"[=<>]", cleaned):        # a relation is not a scalar
        return None
    try:
        expr = parse_expr(cleaned, transformations=TRANSFORMATIONS)
    except Exception:
        return None
    if getattr(expr, "free_symbols", set()):
        return None
    try:
        val = complex(N(expr))
    except Exception:
        return None
    if abs(val.imag) > 1e-9 or math.isnan(val.real) or math.isinf(val.real):
        return None
    return float(val.real)


def parse_coordinate(text: str) -> Optional[tuple]:
    match = re.search(r"\(\s*([^,()]+)\s*,\s*([^,()]+)\s*\)", _common_clean(text))
    if not match:
        return None
    x = evaluate_to_float(match.group(1))
    y = evaluate_to_float(match.group(2))
    if x is None or y is None:
        return None
    return (x, y)


def parse_answer_set(text: str) -> Optional[List[float]]:
    cleaned = _common_clean(text)
    match = re.fullmatch(r"\s*[\[{]([^\]}]+)[\]}]\s*", cleaned)
    if not match:
        return None
    values = [evaluate_to_float(p) for p in match.group(1).split(",")]
    if not values or any(v is None for v in values):
        return None
    return values


# ---------------------------------------------------------------------------
# B7: relation / equation equivalence
# ---------------------------------------------------------------------------
def parse_relation(text: str):
    """'4x + y - 2 = 0' -> the sympy expression (4x + y - 2).

    Returns None when the text isn't a relation, or when the difference is
    constant (that's a numeric comparison, handled elsewhere)."""
    cleaned = _common_clean(text)
    cleaned = re.sub(r"[<>]=?|≤|≥", "=", cleaned)
    parts = cleaned.split("=")
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        return None
    try:
        lhs = parse_expr(parts[0], transformations=TRANSFORMATIONS)
        rhs = parse_expr(parts[1], transformations=TRANSFORMATIONS)
        diff = simplify(lhs - rhs)
    except Exception:
        return None
    if not getattr(diff, "free_symbols", set()):
        return None
    return diff


def relations_match(pred_expr, gold_expr) -> bool:
    """Two equations describe the same locus iff their normalized forms are
    proportional: (4x + y - 2 = 0) == (8x + 2y - 4 = 0) == (y = 2 - 4x)."""
    if pred_expr is None or gold_expr is None:
        return False
    if pred_expr.free_symbols != gold_expr.free_symbols:
        return False
    try:
        if simplify(pred_expr - gold_expr) == 0:
            return True
        ratio = simplify(pred_expr / gold_expr)
        return bool(ratio.is_number and ratio != 0 and ratio.is_finite)
    except Exception:
        return False



# ---------------------------------------------------------------------------
# multi-answer SET matching  (gold like "x+y-9=0; x-y+1=0" or "(1,3); (4,2)")
# A problem that legitimately has several answers (e.g. "find the two lines")
# stores them joined by ';' or ','. The model may give them in any order or an
# equivalent form, so compare them as an order-independent set rather than by
# exact string. Single relations/coordinates are NOT sets (returns None) so the
# existing single-value branches keep handling them unchanged.
# ---------------------------------------------------------------------------
def _split_multi(text):
    """Top-level split on ';'/','/newline/'and'/'ও', keeping parenthesised
    groups intact so '(4, 2)' is never split on its inner comma."""
    t = str(text)
    t = re.sub(r"\s+(?:and|এবং|ও|আর)\s+", ";", t)
    t = t.replace("\n", ";")
    parts, cur, depth = [], "", 0
    for ch in t:
        if ch in "([{":
            depth += 1; cur += ch
        elif ch in ")]}":
            depth = max(0, depth - 1); cur += ch
        elif ch in ";," and depth == 0:
            parts.append(cur); cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


def _parse_part(part):
    """Classify one part as ('rel', expr) | ('coord', tuple) | ('val', float)."""
    rel = parse_relation(part)
    if rel is not None:
        return ("rel", rel)
    coord = parse_coordinate(part)
    if coord is not None:
        return ("coord", coord)
    val = evaluate_to_float(part)
    if val is not None:
        return ("val", val)
    return None


def parse_multi_set(text):
    """A list of >=2 parsed parts, or None when `text` is not a multi-part
    answer of relations/coordinates. Requires at least one relation or
    coordinate so a bare '1, 2' numeric list is left to the other branches."""
    if text is None:
        return None
    parts = _split_multi(text)
    if len(parts) < 2:
        return None
    parsed = [_parse_part(p) for p in parts]
    if any(p is None for p in parsed):
        return None
    if not any(k in ("rel", "coord") for k, _ in parsed):
        return None
    return parsed


def _part_match(pred_part, gold_part, rel_tol, abs_tol):
    (pk, pv), (gk, gv) = pred_part, gold_part
    if gk == "rel" and pk == "rel":
        return relations_match(pv, gv)
    if gk == "coord" and pk == "coord":
        return all(_close(a, b, rel_tol, abs_tol) for a, b in zip(pv, gv))
    if gk == "val" and pk == "val":
        return _close(pv, gv, rel_tol, abs_tol)
    return False


def multi_set_match(pred_parts, gold_parts, rel_tol, abs_tol):
    """True iff every gold part matches a DISTINCT predicted part (any order,
    any equivalent form). Extra predicted parts are ignored."""
    used = [False] * len(pred_parts)
    for g in gold_parts:
        for i, p in enumerate(pred_parts):
            if not used[i] and _part_match(p, g, rel_tol, abs_tol):
                used[i] = True
                break
        else:
            return False
    return True


# ---------------------------------------------------------------------------
# B14: tolerance derived from the gold value's own precision
# ---------------------------------------------------------------------------
def _gold_decimals(gold: str) -> Optional[int]:
    """Decimal places in the gold literal, if it IS a plain decimal literal.
    Gold answers in the corpus are frequently rounded ('7.96' for 7.9577), so
    the tolerance has to absorb the gold's own rounding -- but no more."""
    cleaned = _preprocess(gold)
    m = re.fullmatch(r"[-+]?(\d+)(?:\.(\d+))?", cleaned.strip())
    if not m:
        return None
    return len(m.group(2)) if m.group(2) else 0


def tolerances_for(gold: str):
    """Returns (rel_tol, abs_tol).

    Old values were rel=0.01 / abs=0.02, which passed '100' against '100.9'
    and '0' against '0.019'. Now: two units in the gold's last decimal place,
    and a tight relative floor for exact/integer golds."""
    ndec = _gold_decimals(gold)
    if ndec is None:            # symbolic gold like '2√3' -- compare tightly
        return 1e-4, 1e-9
    if ndec == 0:               # integer gold -- no rounding to absorb
        return 1e-4, 1e-6
    return 1e-4, 1.5 * (10 ** -ndec)


def _close(a: float, b: float, rel_tol: float, abs_tol: float) -> bool:
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


# ---------------------------------------------------------------------------
# bilingual category terms
# ---------------------------------------------------------------------------
CATEGORY_TERMS = {
    "right_angled_triangle": ["right-angled triangle", "right angled triangle",
                              "right triangle", "সমকোণী ত্রিভুজ"],
    "isosceles_triangle": ["isosceles triangle", "সমদ্বিবাহু ত্রিভুজ"],
    "equilateral_triangle": ["equilateral triangle", "সমবাহু ত্রিভুজ"],
    "scalene_triangle": ["scalene triangle", "বিষমবাহু ত্রিভুজ"],
    "obtuse_triangle": ["obtuse-angled triangle", "obtuse triangle", "স্থূলকোণী ত্রিভুজ"],
    "acute_triangle": ["acute-angled triangle", "acute triangle", "সূক্ষ্মকোণী ত্রিভুজ"],
    "square": ["square", "বর্গক্ষেত্র", "বর্গ"],
    "rectangle": ["rectangle", "আয়তক্ষেত্র", "আয়ত"],
    "parallelogram": ["parallelogram", "সামান্তরিক"],
    "rhombus": ["rhombus", "রম্বস"],
    "trapezium": ["trapezium", "trapezoid", "ট্রাপিজিয়াম"],
    "circle": ["circle", "বৃত্ত"],
    "parallel": ["parallel", "সমান্তরাল"],
    "perpendicular": ["perpendicular", "লম্ব"],
    "congruent": ["congruent", "সর্বসম"],
    "similar": ["similar", "সদৃশ"],
    "yes": ["yes", "true", "হ্যাঁ", "সত্য"],
    "no": ["no", "false", "না", "মিথ্যা", "অসত্য"],
}

_CATEGORY_PATTERNS = None


def _category_patterns():
    global _CATEGORY_PATTERNS
    if _CATEGORY_PATTERNS is None:
        forms = [(k, f) for k, fs in CATEGORY_TERMS.items() for f in fs]
        forms.sort(key=lambda kf: -len(kf[1]))
        compiled = []
        for key, form in forms:
            if re.search(r"[A-Za-z]", form):
                pat = re.compile(r"(?<![A-Za-z])" + re.escape(form) + r"(?![A-Za-z])",
                                 re.IGNORECASE)
            else:
                pat = re.compile(rf"(?<![{_BN}])" + re.escape(form) + rf"(?![{_BN}])")
            compiled.append((key, pat))
        _CATEGORY_PATTERNS = compiled
    return _CATEGORY_PATTERNS


def _find_category(text: str) -> Optional[str]:
    cleaned = _strip_wrappers(unicodedata.normalize("NFKC", str(text)))
    for key, pat in _category_patterns():
        if pat.search(cleaned):
            return key
    return None


def category_match(predicted: str, gold: str) -> Optional[bool]:
    pred_key = _find_category(predicted)
    gold_key = _find_category(gold)
    if pred_key is None or gold_key is None:
        return None
    return pred_key == gold_key


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def _representations(predicted: str, gold: str):
    return {
        "gold_multi": parse_multi_set(gold),
        "pred_multi": parse_multi_set(predicted),
        "gold_set": parse_answer_set(gold),
        "pred_coord": parse_coordinate(predicted),
        "gold_coord": parse_coordinate(gold),
        "pred_val": evaluate_to_float(predicted),
        "gold_val": evaluate_to_float(gold),
        "pred_rel": parse_relation(predicted),
        "gold_rel": parse_relation(gold),
        "category": category_match(predicted, gold),
    }


def answers_match(predicted: str, gold: str, rel_tol=None, abs_tol=None) -> bool:
    if predicted is None or gold is None:
        return False
    if exact_match(predicted, gold):                                    # 1
        return True
    r = _representations(predicted, gold)
    _rel, _abs = tolerances_for(gold)
    rel_tol = _rel if rel_tol is None else rel_tol
    abs_tol = _abs if abs_tol is None else abs_tol

    if r["gold_multi"] is not None:                                    # 1.5: set
        if r["pred_multi"] is None:
            return False
        return multi_set_match(r["pred_multi"], r["gold_multi"], rel_tol, abs_tol)
    if r["gold_set"] is not None and r["pred_val"] is not None:         # 2
        return any(_close(r["pred_val"], g, rel_tol, abs_tol) for g in r["gold_set"])
    if r["pred_coord"] is not None and r["gold_coord"] is not None:     # 3
        return all(_close(p, g, rel_tol, abs_tol)
                   for p, g in zip(r["pred_coord"], r["gold_coord"]))
    if r["pred_rel"] is not None and r["gold_rel"] is not None:         # 4
        return relations_match(r["pred_rel"], r["gold_rel"])
    if r["pred_val"] is not None and r["gold_val"] is not None:         # 5
        return _close(r["pred_val"], r["gold_val"], rel_tol, abs_tol)
    if r["category"] is not None:                                       # 6
        return r["category"]
    return False


def match_status(predicted: str, gold: str, **kwargs) -> str:
    """'correct' | 'incorrect' | 'unparseable'.

    'unparseable' means the two strings had no shared representation to
    compare at all -- never fold these into the wrong-answer count."""
    if predicted is None or gold is None:
        return "unparseable"
    if exact_match(predicted, gold):
        return "correct"
    r = _representations(predicted, gold)
    comparable = (
        (r["gold_multi"] is not None)
        or (r["gold_set"] is not None and r["pred_val"] is not None)
        or (r["pred_coord"] is not None and r["gold_coord"] is not None)
        or (r["pred_rel"] is not None and r["gold_rel"] is not None)
        or (r["pred_val"] is not None and r["gold_val"] is not None)
        or r["category"] is not None
    )
    if not comparable:
        return "unparseable"
    return "correct" if answers_match(predicted, gold, **kwargs) else "incorrect"