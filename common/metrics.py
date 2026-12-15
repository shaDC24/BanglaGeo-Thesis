"""
Accuracy / exact-match / macro precision-recall-F1 / balanced accuracy / AUROC,
computed without sklearn.

WHAT WAS WRONG (and is fixed here)
----------------------------------
Entailment labels are the STRINGS "True"/"False", but the raw CSVs are read
back with pandas, which turns the gold/predicted columns into Python BOOLEANS.
`True in ["True", "False"]` is False, so every row was skipped as an "invalid
gold" and precision/recall/F1/AUROC all came out as 0.0 while accuracy (which
uses match_status) looked fine.

Every label is now passed through `_norm_label()` before any comparison, so
True / "True" / "true" / " TRUE " / 1.0 all become "True".

HOW THE SCORES ARE DEFINED
--------------------------
macro F1 / precision / recall
    Standard one-vs-rest per label, averaged over `labels` (zero_division=0).
    Verified equal to sklearn.metrics.f1_score(average="macro").

balanced_accuracy_macro
    Per-label (TPR + TNR) / 2, macro-averaged. For binary tasks this equals
    sklearn.metrics.balanced_accuracy_score.

auroc_macro
    * If records carry a continuous score -- `p_true` (probability / confidence
      that the answer is labels[0], i.e. "True") -- a genuine threshold-swept,
      rank-based AUROC is computed (binary tasks only).
    * Otherwise it is the AUROC of the hard predictions: the ROC curve has a
      single operating point (FPR, TPR), and the trapezoidal area is exactly
      (TPR + TNR) / 2. This is what sklearn.roc_auc_score returns when given
      0/1 predictions, but it is a LOWER-RESOLUTION estimate than an AUROC from
      scores. The `auroc_source` column says which one was used
      ("scores" or "hard_labels") -- state this in the table caption.

An unparseable prediction counts as "not this label" for every class. A run
where NOTHING parsed scores AUROC = 0.5 while accuracy = 0.0, so always read it
next to n_unparseable.
"""

import math
from collections import Counter

import pandas as pd

from common.extraction import LABELS_BY_QUESTION_TYPE

METRIC_COLUMNS = [
    # headline scores
    "n_samples", "accuracy", "exact_match_rate",
    "precision_macro", "recall_macro", "f1_macro",
    "balanced_accuracy_macro", "auroc_macro", "auroc_source",
    # failure breakdown
    "n_correct", "n_incorrect", "n_unparseable",
    "n_invalid_gold", "n_truncated", "n_no_answer_marker", "n_parse_failed",
    "n_error",
]

SCORE_FIELD = "p_true"   # optional per-record P(answer == labels[0])


# --------------------------------------------------------------------------
# label normalisation -- the actual bug fix
# --------------------------------------------------------------------------
def _norm_label(value):
    """Map any representation of a label to a canonical string (or None)."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, bool):
        return "True" if value else "False"
    s = str(value).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return None
    low = s.lower()
    if low in ("true", "1", "1.0"):
        # only collapse 1/0 to True/False when the task is True/False; the
        # caller passes canonical labels, so check against them below.
        return "True"
    if low in ("false", "0", "0.0"):
        return "False"
    return s


def _canon_labels(labels):
    return [str(l).strip() if not isinstance(l, bool) else ("True" if l else "False")
            for l in labels]


def _norm_for(value, labels):
    """Normalise `value`, but only apply the True/False collapsing when the
    label set is actually True/False (so MCQ letters / '1','0' are untouched)."""
    if set(labels) == {"True", "False"}:
        return _norm_label(value)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    s = str(value).strip()
    return s or None


# --------------------------------------------------------------------------
# rank-based AUROC (Mann-Whitney U, ties get average rank)
# --------------------------------------------------------------------------
def _auc_from_scores(y_true_pos: list, scores: list):
    """y_true_pos: list of bool (is positive). Returns None if one class missing."""
    n_pos = sum(y_true_pos)
    n_neg = len(y_true_pos) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1          # 1-based average rank
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_sum_pos = sum(r for r, y in zip(ranks, y_true_pos) if y)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def compute_metrics(records: list, labels=None) -> dict:
    """`records` is a list of result dicts as produced by common/runner.py."""
    n = len(records)
    if n == 0:
        out = {c: (0 if c.startswith("n_") else 0.0) for c in METRIC_COLUMNS}
        out["auroc_source"] = None
        return out

    statuses = [r.get("match_status") for r in records]
    counts = Counter(statuses)
    extraction = Counter(r.get("extraction_status") for r in records)

    n_correct = counts.get("correct", 0)
    em_flags = [r.get("exact_match") for r in records if r.get("exact_match") is not None]

    out = {
        "n_samples": n,
        "accuracy": n_correct / n,
        "exact_match_rate": (sum(1 for f in em_flags if f) / n) if n else 0.0,
        "precision_macro": None,
        "recall_macro": None,
        "f1_macro": None,
        "balanced_accuracy_macro": None,
        "auroc_macro": None,
        "auroc_source": None,
        "n_correct": n_correct,
        "n_incorrect": counts.get("incorrect", 0),
        "n_unparseable": counts.get("unparseable", 0),
        "n_invalid_gold": sum(1 for r in records if r.get("gold_answer") is None),
        "n_truncated": extraction.get("truncated", 0),
        "n_no_answer_marker": extraction.get("no_answer_marker", 0),
        "n_parse_failed": extraction.get("parse_failed", 0),
        "n_error": extraction.get("inference_error", 0),
    }

    if not labels:
        return out

    labels = _canon_labels(labels)
    label_set = set(labels)

    tp, fp, fn = Counter(), Counter(), Counter()
    valid = []            # (gold, pred, record) for rows with a usable gold
    for r in records:
        gold = _norm_for(r.get("gold_answer"), labels)
        pred = _norm_for(r.get("predicted_answer"), labels)
        if gold not in label_set:
            continue                       # unusable gold -> excluded, never a crash
        valid.append((gold, pred, r))
        if pred == gold:
            tp[gold] += 1
        else:
            fn[gold] += 1
            if pred in label_set:
                fp[pred] += 1
    n_valid = len(valid)

    precision, recall, f1, bal_acc = {}, {}, {}, {}
    for label in labels:
        p_den = tp[label] + fp[label]
        r_den = tp[label] + fn[label]
        prec = tp[label] / p_den if p_den else 0.0
        rec = tp[label] / r_den if r_den else 0.0
        precision[label], recall[label] = prec, rec
        f1[label] = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

        true_neg = n_valid - tp[label] - fp[label] - fn[label]
        spec_den = true_neg + fp[label]
        specificity = true_neg / spec_den if spec_den else 0.0
        bal_acc[label] = (rec + specificity) / 2

    k = len(labels)
    out["precision_macro"] = sum(precision.values()) / k
    out["recall_macro"] = sum(recall.values()) / k
    out["f1_macro"] = sum(f1.values()) / k
    out["balanced_accuracy_macro"] = sum(bal_acc.values()) / k

    # ---- AUROC ---------------------------------------------------------
    auroc = None
    if len(labels) == 2:
        pos = labels[0]                    # "True" for entailment
        scored = [(g == pos, r.get(SCORE_FIELD)) for g, _, r in valid
                  if r.get(SCORE_FIELD) is not None
                  and not (isinstance(r.get(SCORE_FIELD), float)
                           and math.isnan(r.get(SCORE_FIELD)))]
        # use real scores only if EVERY valid row has one (no partial mixing)
        if scored and len(scored) == n_valid:
            auroc = _auc_from_scores([y for y, _ in scored],
                                     [float(s) for _, s in scored])
            if auroc is not None:
                out["auroc_source"] = "scores"
    if auroc is None:
        # AUROC of hard predictions == (TPR + TNR) / 2, macro over labels.
        auroc = out["balanced_accuracy_macro"]
        out["auroc_source"] = "hard_labels"
    out["auroc_macro"] = auroc
    return out


def _norm_group(value) -> str:
    s = str(value if value is not None else "unknown").strip().lower()
    return s if s else "unknown"


def compute_metrics_table(results: list, question_type: str) -> pd.DataFrame:
    """One row per (prompt_type, group_by, group_value).

    `group_by` is 'topic', 'class' (class level), or 'overall'.
    """
    labels = LABELS_BY_QUESTION_TYPE[question_type]
    rows = []
    prompt_types = sorted({r["prompt_type"] for r in results})

    for prompt_type in prompt_types:
        subset = [r for r in results if r["prompt_type"] == prompt_type]

        for topic in sorted({_norm_group(r.get("topic")) for r in subset}):
            group = [r for r in subset if _norm_group(r.get("topic")) == topic]
            rows.append({"prompt_type": prompt_type, "group_by": "topic",
                         "group": topic, **compute_metrics(group, labels)})

        for cls in sorted({_norm_group(r.get("class_level")) for r in subset}):
            group = [r for r in subset if _norm_group(r.get("class_level")) == cls]
            rows.append({"prompt_type": prompt_type, "group_by": "class",
                         "group": cls, **compute_metrics(group, labels)})

        rows.append({"prompt_type": prompt_type, "group_by": "overall",
                     "group": "all", **compute_metrics(subset, labels)})

    rows.append({"prompt_type": "ALL", "group_by": "overall", "group": "all",
                 **compute_metrics(results, labels)})

    return pd.DataFrame(rows, columns=["prompt_type", "group_by", "group"] + METRIC_COLUMNS)


def majority_baseline(results: list) -> dict:
    """Accuracy of always predicting the most frequent gold label."""
    golds = [r.get("gold_answer") for r in results if r.get("gold_answer") is not None]
    if not golds:
        return {"majority_label": None, "majority_baseline_accuracy": None}
    label, count = Counter(golds).most_common(1)[0]
    return {"majority_label": label, "majority_baseline_accuracy": count / len(golds)}