"""
Answer extraction + gold normalization, per question_type.

Every extractor returns (predicted, extraction_status) so the runner can tell
apart "model was cut off", "model produced no answer line", and "parser
couldn't read the answer line" -- three different diagnostic buckets that the
failure-taxonomy analysis needs kept separate.
"""

import re
import unicodedata
from typing import Optional, Tuple

from common import free_form
from common.answer_match import (       # used by the MCQ "answered by value" path
    answers_match,
    evaluate_to_float,
    exact_match,
)

# Bump when scoring semantics change; the runner uses it to auto-invalidate
# rows that were scored by an older version.
# 2.1 (2026-12-02): \boxed{} support + LaTeX-delimiter skip + Bangla option-letter
#   boundary fix. See PROBLEMS_AND_FIXES_LOG.md (B2, B16). The paper's tables were
#   produced from 2.0 predictions + scoring/qwen.py; do NOT --rescore the paper's
#   raw files in place if you need the published numbers byte-for-byte.
# 2.2 (2026-12-30): word/visual problems accept the same answer in another form
#   (value/point/equation lists in any order, ±, "e = 3/5" vs "3/5", 2:5 vs 2/5,
#   English terms, BC vs CB ...). See match_other_form in common/free_form.py.
#   Outputs that never state a final answer are incorrect (the last line of
#   unfinished reasoning is no longer used), and a label gold such as "q" needs an
#   answer that names only that label ("p and q" is wrong).
SCORING_VERSION = "2.2"

_BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_BN = r"\u0980-\u09FF"


# ---------------------------------------------------------------------------
# <think> handling
# ---------------------------------------------------------------------------
_THINK_FULL = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_THINK_CLOSE_ONLY = re.compile(r"(.*?)</think>", re.DOTALL)


def split_thinking(generated_text: str) -> Tuple[str, str]:
    """Returns (thinking_trace, final_text)."""
    text = generated_text or ""
    match = _THINK_FULL.search(text)
    if not match:
        match = _THINK_CLOSE_ONLY.match(text)
    if match:
        thinking_trace = match.group(1).strip()
        final_text = text[match.end():].strip()
        final_text = re.sub(r"</?answer>", "", final_text).strip()
        if not final_text:
            return thinking_trace, ""
        return thinking_trace, final_text
    return "", text.strip()


# ---------------------------------------------------------------------------
# locating the answer region
# ---------------------------------------------------------------------------
_MARKER_PATTERNS = [
    re.compile(r"(?:^|[\n\r*_#>\-\s])(?:final\s+answer|answer)\s*[:：\-–]\s*",
               re.IGNORECASE),
    re.compile(rf"(?:^|[\n\r*_#>\-\s])(?:চূড়ান্ত\s+উত্তর|উত্তর)\s*[:：\-–]\s*(?![{_BN}])"),
]
_MARKER_LOOSE = [
    re.compile(r"(?:^|[\n\r*_#>\s])(?:final\s+answer|answer)\b", re.IGNORECASE),
    re.compile(rf"(?:^|[\n\r*_#>\s])(?:চূড়ান্ত\s+উত্তর|উত্তর)(?![{_BN}])"),
]


def answer_regions(text: str):
    """Candidate answer regions, most-likely (last labelled marker) first."""
    if not text:
        return []
    spans = []
    for pattern in _MARKER_PATTERNS:
        spans.extend(m.end() for m in pattern.finditer(text))
    if not spans:
        for pattern in _MARKER_LOOSE:
            spans.extend(m.end() for m in pattern.finditer(text))

    regions = [text[i:].strip() for i in sorted(spans, reverse=True)]

    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        regions.append(lines[-1])
    return [r for r in regions if r]


def has_answer_marker(text: str) -> bool:
    return any(p.search(text or "") for p in _MARKER_PATTERNS)


# ---------------------------------------------------------------------------
# entailment: True / False
# ---------------------------------------------------------------------------
BANGLA_LABEL_TO_BOOL = {"সত্য": "True", "মিথ্যা": "False", "অসত্য": "False"}
_TRUE_WORDS = r"true|correct|valid|সত্য|ঠিক|হ্যাঁ"
_FALSE_WORDS = r"false|incorrect|invalid|wrong|মিথ্যা|অসত্য|ভুল|না"
_BOOL_PATTERN = re.compile(
    rf"(?<![A-Za-z])({_TRUE_WORDS}|{_FALSE_WORDS})(?![A-Za-z])", re.IGNORECASE
)
_TRUE_SET = {w.lower() for w in _TRUE_WORDS.split("|")}


def _bool_from_region(region: str) -> Optional[str]:
    """Take the LAST truth token in the region, not the first."""
    matches = list(_BOOL_PATTERN.finditer(region))
    if not matches:
        return None
    token = matches[-1].group(1).lower()
    return "True" if token in _TRUE_SET else "False"


def extract_entailment(text: str, context=None) -> Tuple[Optional[str], str]:
    if not text or not text.strip():
        return None, "empty_output"
    for region in answer_regions(text):
        value = _bool_from_region(region)
        if value is not None:
            return value, "ok"
    if not has_answer_marker(text):
        return None, "no_answer_marker"
    return None, "parse_failed"


def normalize_gold_entailment(value):
    if value is None:
        return None
    # numpy.bool_ is NOT an instance of bool, so test by name too.
    if isinstance(value, bool) or type(value).__name__ in ("bool_", "bool"):
        return "True" if bool(value) else "False"
    s = str(value).strip()
    if s in BANGLA_LABEL_TO_BOOL:
        return BANGLA_LABEL_TO_BOOL[s]
    if s.lower() in ("true", "false", "t", "f", "1", "0", "yes", "no"):
        return "True" if s.lower() in ("true", "t", "1", "yes") else "False"
    return None


# ---------------------------------------------------------------------------
# mcq: A / B / C / D
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# \boxed{...} support (v2.1). Qwen2.5-VL, Pixtral and several reasoning models
# end with  "### Final Answer:\n\[\n\boxed{10}\n\]". The line-based extractor
# then returned the literal "\[" -- Qwen scored ~0 on GeoWP/VisGeo and the MCQ
# CoT rows fell to 0.25 (paper value 0.92). Logic mirrors scoring/qwen.py, which
# the paper used for Qwen, but handles nested braces properly.
# ---------------------------------------------------------------------------
_LATEX_DELIM = re.compile(r"^\s*(?:\\\[|\\\]|\$\$|\\\(|\\\))\s*$")


def last_boxed(text: str) -> Optional[str]:
    """Raw content of the LAST \boxed{...} in text (brace-balanced), or None."""
    if not text:
        return None
    found, i = None, 0
    while True:
        j = text.find("\\boxed{", i)
        if j < 0:
            return found
        k, depth = j + 7, 1
        while k < len(text) and depth:
            depth += (text[k] == "{") - (text[k] == "}")
            k += 1
        if depth == 0:
            found = text[j + 7:k - 1]
        i = k


def clean_boxed(raw: Optional[str]) -> Optional[str]:
    """LaTeX inside \boxed{} -> plain answer string answers_match can read."""
    if raw is None:
        return None
    s = raw.strip()
    s = re.sub(r"\\+text\{([^{}]*)\}", r"\1", s)
    # innermost-first, repeated: \frac{\sqrt{3}}{2} -> \frac{√3}{2} -> √3/2
    for _ in range(4):
        prev = s
        s = re.sub(r"\\+sqrt\{(\w+)\}", r"√\1", s)          # \sqrt{3}  -> √3
        s = re.sub(r"\\+sqrt\{([^{}]+)\}", r"√(\1)", s)      # \sqrt{a+b} -> √(a+b)
        s = re.sub(r"\\+[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        if s == prev:
            break
    s = re.sub(r"(?<!√)\(([\w√π.]+)\)", r"\1", s)      # (3)/(4) -> 3/4, (8√3)/(3) -> 8√3/3
    s = re.sub(r"\\+pi\b", "π", s)
    s = re.sub(r"\^\{?\\*circ\}?", "", s)   # drop degree mark (as scoring/qwen.py did)
    s = re.sub(r"\\+[a-zA-Z]+\s*", "", s)
    s = re.sub(r"[{}]", "", s)
    s = s.translate(_BANGLA_DIGITS).strip().strip(".,;").strip()
    return s or None


_BOXED_LETTER = re.compile(
    r"^\s*\(?\s*([A-Da-dকখগঘ])\s*\)?(?![A-Za-z0-9\u0980-\u09FF])")


BANGLA_OPTION_TO_LETTER = {"ক": "A", "খ": "B", "গ": "C", "ঘ": "D"}

_MCQ_LABELLED = [
    re.compile(r"^\s*[\(\[]?\s*([ABCDabcd])\s*[\)\].:,]", re.MULTILINE),
    re.compile(r"^\s*([ABCDabcd])\s*$", re.MULTILINE),
    re.compile(r"\boption\s*[\(\[]?\s*([ABCDabcd])\b", re.IGNORECASE),
    re.compile(r"\bchoice\s*[\(\[]?\s*([ABCDabcd])\b", re.IGNORECASE),
    re.compile(r"[\(\[]\s*([ABCDabcd])\s*[\)\]]"),
    # A Bangla option letter must stand alone: not glued to other Bangla letters
    # (the old optional-delimiter pattern matched the ক inside "কোণ" -> "A").
    re.compile(rf"(?<![{_BN}])[\(\[]?\s*([কখগঘ])\s*(?:[\)\].:,]|(?![{_BN}]))"),
]
_MCQ_BARE = re.compile(r"(?<![A-Za-z0-9])([ABCD])(?![A-Za-z0-9])")

_FIGURE_TOKENS = re.compile(
    r"[△∠▱⊿∆]\s*[A-Z]+|(?<![A-Za-z])[A-Z]{2,}(?![a-z])|(?<![A-Za-z])[A-Z][\u2080-\u2089'′]"
)


def _mcq_letter_from_region(region: str) -> Optional[str]:
    region = re.sub(r"^[\s*_`]+", "", region)       # "**C) ..." -> "C) ..."
    for pattern in _MCQ_LABELLED:
        match = pattern.search(region)
        if match:
            token = match.group(1)
            return BANGLA_OPTION_TO_LETTER.get(token, token.upper())
    first_line = region.strip().split("\n")[0]
    masked = _FIGURE_TOKENS.sub(" ", first_line)
    found = {m.group(1).upper() for m in _MCQ_BARE.finditer(masked)}
    return found.pop() if len(found) == 1 else None


def _mcq_letter_from_value(region: str, options: dict) -> Optional[str]:
    """Model answered with the option's VALUE instead of its letter."""
    if not options:
        return None
    line = region.strip().split("\n")[0].strip()
    if not line:
        return None

    candidates = [line]
    if "=" in line:
        candidates.append(line.rsplit("=", 1)[-1].strip())
    tail = re.findall(r"[-+]?\d+(?:\.\d+)?(?:\s*/\s*\d+)?", line)
    if tail:
        candidates.append(tail[-1])

    for candidate in candidates:
        if not candidate:
            continue
        hits = [
            letter for letter, value in options.items()
            if value is not None
            and (exact_match(candidate, str(value)) or answers_match(candidate, str(value)))
        ]
        if len(hits) == 1:
            return hits[0]
    return None


def extract_mcq(text: str, context=None) -> Tuple[Optional[str], str]:
    if not text or not text.strip():
        return None, "empty_output"
    options = (context or {}).get("options")
    boxed = last_boxed(text)
    if boxed is not None:
        m = _BOXED_LETTER.match(re.sub(r"\\+text\{([^{}]*)\}", r"\1", boxed))
        if m:
            token = m.group(1)
            return BANGLA_OPTION_TO_LETTER.get(token, token.upper()), "ok_boxed"
    regions = answer_regions(text)
    for region in regions:
        letter = _mcq_letter_from_region(region)
        if letter:
            return letter, "ok"
    for region in regions:
        letter = _mcq_letter_from_value(region, options)
        if letter:
            return letter, "ok_via_value"
    if not has_answer_marker(text):
        return None, "no_answer_marker"
    return None, "parse_failed"


def normalize_gold_mcq(value):
    if value is None:
        return None
    s = str(value).strip()
    if s in BANGLA_OPTION_TO_LETTER:
        return BANGLA_OPTION_TO_LETTER[s]
    s = s.upper().strip("()[].: ")
    return s if s in ("A", "B", "C", "D") else None


# ---------------------------------------------------------------------------
# word_problem / visual_problem: free-form
# ---------------------------------------------------------------------------
_STOP_LINE = re.compile(
    r"^\s*(?:reasoning|explanation|note|therefore|so\b|thus\b|hence\b|"
    r"this is|the final|ব্যাখ্যা|কারণ)", re.IGNORECASE
)


def _clean_answer_line(region: str) -> Optional[str]:
    """First non-empty line of the region, tolerating a newline after the colon."""
    if not region:
        return None
    candidate = region.lstrip(" \t:：-–\r\n")
    for line in candidate.splitlines():
        line = line.strip().strip("*_` ")
        if not line:
            continue
        if _LATEX_DELIM.match(line):        # "\[", "$$" ... never an answer
            continue
        if _STOP_LINE.match(line):
            continue
        line = line.translate(_BANGLA_DIGITS).strip().strip(".,;")
        if line:
            return line
    return None


def extract_word_problem_answer(text: str, context=None) -> Tuple[Optional[str], str]:
    """Used for word_problem AND visual_problem (see common/free_form.py).

    The last "Answer:" / "উত্তর:" marker wins, then the last \\boxed{}, then another
    explicit final statement. Without one the model reached no answer: None.
    The answer is kept as written (LaTeX included)."""
    if not text or not text.strip():
        return None, "empty_output"
    value = free_form.extract_answer(
        text, truncated=bool((context or {}).get("truncated"))).translate(_BANGLA_DIGITS)
    # a lone boxed number or numeric fraction is stored tidily: \boxed{\frac{1}{4}} -> 1/4
    simple = re.fullmatch(r"\\boxed\{(-?[\d.]+|\\[dt]?frac\{\d+\}\{\d+\})\}", value)
    if simple:
        return clean_boxed(value[len("\\boxed{"):-1]), "ok_boxed"
    if value:
        return value, "ok_boxed" if "\\boxed" in value else "ok"
    if not has_answer_marker(text):
        return None, "no_answer_marker"
    return None, "parse_failed"


def normalize_gold_word_problem(value):
    if value is None:
        return None
    s = str(value).translate(_BANGLA_DIGITS).strip()
    return s if s else None


# ---------------------------------------------------------------------------
# dispatch
#
# MUST stay at the BOTTOM of this file: these dicts reference the functions
# above by name, so Python has to have defined them first. Pasting this block
# higher up raises `NameError: name 'extract_entailment' is not defined`.
# ---------------------------------------------------------------------------
EXTRACTORS = {
    "entailment": extract_entailment,
    "mcq": extract_mcq,
    "word_problem": extract_word_problem_answer,
    # visual_problem answers are free-form, exactly like word_problem -- the
    # image changes what the model SEES, not the shape of what it WRITES.
    "visual_problem": extract_word_problem_answer,
}

GOLD_NORMALIZERS = {
    "entailment": normalize_gold_entailment,
    "mcq": normalize_gold_mcq,
    "word_problem": normalize_gold_word_problem,
    "visual_problem": normalize_gold_word_problem,
}

LABELS_BY_QUESTION_TYPE = {
    "entailment": ["True", "False"],
    "mcq": ["A", "B", "C", "D"],
    "word_problem": None,      # open-ended -- semantic match, not a label set
    "visual_problem": None,    # ditto
}

# Question types whose answers are free-form and must go through the semantic
# matcher in common/free_form.py rather than string equality. Without this,
# visual_problem would fall through to `predicted == gold` and score
# "12√5" against "12*sqrt(5)" as wrong.
FREE_FORM_QUESTION_TYPES = {"word_problem", "visual_problem"}


def get_status(question_type: str, predicted, gold, question=None) -> str:
    """'correct' | 'incorrect' | 'unparseable'. `question` (free-form only) tells which
    part of a several-part answer was asked for."""
    if predicted is None and gold is not None and question_type in FREE_FORM_QUESTION_TYPES:
        return "incorrect"           # no final answer; extraction_status says why
    if predicted is None or gold is None:
        return "unparseable"
    if question_type in FREE_FORM_QUESTION_TYPES:
        return "correct" if free_form.answers_match(predicted, gold, question) else "incorrect"
    return "correct" if predicted == gold else "incorrect"


def is_correct(question_type: str, predicted, gold) -> bool:
    return get_status(question_type, predicted, gold) == "correct"


def exact_match_flag(question_type: str, predicted, gold) -> Optional[bool]:
    """Strict string equality after normalization -- the 'Exact Match Rate'
    column, reported ALONGSIDE (never instead of) the semantic accuracy."""
    if predicted is None or gold is None:
        return None
    if question_type in FREE_FORM_QUESTION_TYPES:
        return free_form.exact_match(predicted, gold)
    return str(predicted).strip() == str(gold).strip()