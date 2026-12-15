# """
# Dataset schema layer: column-name aliasing + content-derived stable IDs.

# WHY THIS EXISTS
# ---------------
# B1: contributor CSVs use `Problem_Text_BN` / `option-A` / `Answer`, while the
#     runner wanted `problem` / `option_a` / `answer`. Rather than renaming every
#     CSV (and breaking again the next time someone exports with different
#     casing), we normalize headers ONCE, here, on load.

# B2: `ID` was the sequential merge counter. It shifts whenever a source file is
#     added or reordered, so results keyed on it silently de-align from the data.
#     We now derive a `uid` from the CONTENT of the row (problem text + options),
#     so the same problem gets the same uid forever, regardless of row order,
#     file splits, or re-merges.

# The uid is what results are keyed on. The original ID/number column is still
# carried through as `source_id` for human cross-reference.
# """

# import hashlib
# import re
# import unicodedata

# import pandas as pd

# # ---------------------------------------------------------------------------
# # Column aliasing
# # ---------------------------------------------------------------------------
# # canonical name -> every spelling we have seen (or can reasonably expect).
# # Matching is done on a normalized form of the header (lowercased, with
# # spaces/hyphens/dots collapsed to underscores), so "option-A", "Option A",
# # "OPTION_A" and "optionA" all land on "option_a" without needing an entry each.
# COLUMN_ALIASES = {
#     "problem": [
#         "problem", "problem_text_bn", "problem_text", "question",
#         "question_bn", "problem_bn", "statement",
#     ],
#     "statement": ["statement", "problem_text_bn", "problem", "question"],
#     "option_a": ["option_a", "a", "opt_a", "choice_a"],
#     "option_b": ["option_b", "b", "opt_b", "choice_b"],
#     "option_c": ["option_c", "c", "opt_c", "choice_c"],
#     "option_d": ["option_d", "d", "opt_d", "choice_d"],
#     "answer": ["answer", "gold", "gold_answer", "correct_answer", "ans"],
#     "validity": ["validity", "label", "truth_value", "is_true", "gold"],
#     "source_id": ["id", "number", "problem_no", "original_id", "sl", "serial"],
#     "source": ["source", "source_file", "book"],
#     "class_level": ["class", "class_level", "grade"],
#     "topic": ["type", "topic", "question_pattern", "category_topic"],
#     "category": ["category", "question_category"],
#     "diagram_image": ["diagram_image", "image", "image_path", "diagram"],
#     "answer_image": ["answer_image", "answer_img"],
#     "explanation": ["explanation", "solution", "rationale"],
# }

# # question_type -> canonical columns that MUST resolve
# REQUIRED_CANONICAL = {
#     "entailment": ["statement", "validity"],
#     "mcq": ["problem", "option_a", "option_b", "option_c", "option_d", "answer"],
#     "word_problem": ["problem", "answer"],
# }

# # columns that contribute to the content hash, per question_type.
# # Options are included for MCQ so that a re-lettered/shuffled variant of the
# # same stem is correctly treated as a DIFFERENT item (this matters for the
# # planned option-randomization ablation).
# UID_FIELDS = {
#     "entailment": ["statement"],
#     "mcq": ["problem", "option_a", "option_b", "option_c", "option_d"],
#     "word_problem": ["problem"],
# }


# def _norm_header(name: str) -> str:
#     s = str(name).replace("\ufeff", "").strip().lower()
#     s = re.sub(r"[\s\-.]+", "_", s)
#     s = re.sub(r"_+", "_", s).strip("_")
#     return s


# def resolve_columns(df: pd.DataFrame, question_type: str):
#     """Returns (canonical_name -> actual_df_column) for everything we can find.

#     A canonical name is only mapped to a column if that column is not already
#     claimed by a higher-priority canonical name. Priority = order of the alias
#     list, so `statement` prefers a real `statement` column and only falls back
#     to `Problem_Text_BN` when there isn't one.
#     """
#     by_norm = {}
#     for col in df.columns:
#         by_norm.setdefault(_norm_header(col), col)

#     mapping = {}
#     claimed = set()

#     # Resolve the required columns first so they win any contested alias.
#     order = list(REQUIRED_CANONICAL[question_type])
#     order += [c for c in COLUMN_ALIASES if c not in order]

#     for canonical in order:
#         for alias in COLUMN_ALIASES.get(canonical, []):
#             actual = by_norm.get(alias)
#             if actual is not None and actual not in claimed:
#                 mapping[canonical] = actual
#                 claimed.add(actual)
#                 break
#     return mapping


# def validate_columns(mapping: dict, question_type: str, csv_path: str, df: pd.DataFrame):
#     missing = [c for c in REQUIRED_CANONICAL[question_type] if c not in mapping]
#     if missing:
#         raise ValueError(
#             f"{csv_path}: could not resolve required column(s) {missing} for "
#             f"question_type={question_type}.\n"
#             f"  CSV headers found : {list(df.columns)}\n"
#             f"  Accepted spellings: "
#             + "; ".join(f"{c} <- {COLUMN_ALIASES[c]}" for c in missing)
#         )


# # ---------------------------------------------------------------------------
# # Content-derived stable IDs
# # ---------------------------------------------------------------------------
# _BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


# def _canonical_text(value) -> str:
#     """Aggressively normalized text for hashing. The goal is that cosmetic
#     edits (whitespace, Bangla vs ASCII digits, unicode composition) do NOT
#     change the uid, while a genuine content change DOES."""
#     if value is None or (isinstance(value, float) and pd.isna(value)):
#         return ""
#     s = unicodedata.normalize("NFKC", str(value))
#     s = s.translate(_BANGLA_DIGITS)
#     s = re.sub(r"\s+", " ", s)
#     return s.strip().casefold()


# def compute_uid(row, mapping: dict, question_type: str) -> str:
#     parts = []
#     for canonical in UID_FIELDS[question_type]:
#         col = mapping.get(canonical)
#         parts.append(_canonical_text(row[col]) if col else "")
#     payload = f"{question_type}\x1f" + "\x1f".join(parts)
#     return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


# def attach_uids(df: pd.DataFrame, mapping: dict, question_type: str) -> pd.DataFrame:
#     """Adds a `uid` column. Exact-duplicate rows (same hashed content) get a
#     `#2`, `#3`, ... suffix so uids stay unique within the file -- otherwise
#     resume would treat two genuinely separate rows as one unit of work."""
#     df = df.copy()
#     uids = [compute_uid(row, mapping, question_type) for _, row in df.iterrows()]
#     seen = {}
#     unique = []
#     for u in uids:
#         seen[u] = seen.get(u, 0) + 1
#         unique.append(u if seen[u] == 1 else f"{u}#{seen[u]}")
#     df["uid"] = unique
#     n_dupes = sum(1 for u in unique if "#" in u)
#     if n_dupes:
#         print(f"  NOTE: {n_dupes} row(s) have content identical to an earlier "
#               f"row; disambiguated with a #N suffix on the uid.")
#     return df


# def load_dataset(csv_path: str, question_type: str, limit=None):
#     """Read a task CSV, resolve its columns, and attach stable uids.

#     Returns (df_with_uid, column_mapping).
#     """
#     df = pd.read_csv(csv_path, encoding="utf-8-sig")
#     df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
#     if limit:
#         df = df.head(limit).copy()

#     mapping = resolve_columns(df, question_type)
#     validate_columns(mapping, question_type, csv_path, df)
#     df = attach_uids(df, mapping, question_type)

#     resolved = ", ".join(f"{k}<-'{v}'" for k, v in sorted(mapping.items())
#                          if k in REQUIRED_CANONICAL[question_type])
#     print(f"  Columns resolved: {resolved}")
#     return df, mapping


# def get(row, mapping: dict, canonical: str, default=None):
#     """Read a canonical field off a row, or `default` if that column is absent."""
#     col = mapping.get(canonical)
#     if col is None:
#         return default
#     value = row[col]
#     if isinstance(value, float) and pd.isna(value):
#         return default
#     return value



"""
Dataset schema layer: column-name aliasing + content-derived stable IDs.

WHY THIS EXISTS
---------------
B1: contributor CSVs use `Problem_Text_BN` / `option-A` / `Answer`, while the
    runner wanted `problem` / `option_a` / `answer`. Rather than renaming every
    CSV (and breaking again the next time someone exports with different
    casing), we normalize headers ONCE, here, on load.

B2: `ID` was the sequential merge counter. It shifts whenever a source file is
    added or reordered, so results keyed on it silently de-align from the data.
    We now derive a `uid` from the CONTENT of the row (problem text + options),
    so the same problem gets the same uid forever, regardless of row order,
    file splits, or re-merges.

The uid is what results are keyed on. The original ID/number column is still
carried through as `source_id` for human cross-reference.
"""

import hashlib
import re
import unicodedata

import pandas as pd

# ---------------------------------------------------------------------------
# Column aliasing
# ---------------------------------------------------------------------------
# canonical name -> every spelling we have seen (or can reasonably expect).
# Matching is done on a normalized form of the header (lowercased, with
# spaces/hyphens/dots collapsed to underscores), so "option-A", "Option A",
# "OPTION_A" and "optionA" all land on "option_a" without needing an entry each.
COLUMN_ALIASES = {
    "problem": [
        "problem", "problem_text_bn", "problem_text", "question",
        "question_bn", "problem_bn", "statement",
    ],
    "statement": ["statement", "problem_text_bn", "problem", "question"],
    "option_a": ["option_a", "a", "opt_a", "choice_a"],
    "option_b": ["option_b", "b", "opt_b", "choice_b"],
    "option_c": ["option_c", "c", "opt_c", "choice_c"],
    "option_d": ["option_d", "d", "opt_d", "choice_d"],
    "answer": ["answer", "gold", "gold_answer", "correct_answer", "ans"],
    "validity": ["validity", "label", "truth_value", "is_true", "gold"],
    "source_id": ["id", "number", "problem_no", "original_id", "sl", "serial"],
    "source": ["source", "source_file", "book"],
    "class_level": ["class", "class_level", "grade"],
    "topic": ["type", "topic", "question_pattern", "category_topic"],
    "category": ["category", "question_category"],
    "diagram_image": ["diagram_image", "image", "image_path", "diagram"],
    "answer_image": ["answer_image", "answer_img"],
    "explanation": ["explanation", "solution", "rationale"],
    "perception": ["perception", "perceptions", "description", "diagram_description"],
}

# question_type -> canonical columns that MUST resolve
REQUIRED_CANONICAL = {
    "entailment": ["statement", "validity"],
    "mcq": ["problem", "option_a", "option_b", "option_c", "option_d", "answer"],
    "word_problem": ["problem", "answer"],
    "visual_problem": ["problem", "answer"],   # diagram_image is optional but expected
}

# columns that contribute to the content hash, per question_type.
# Options are included for MCQ so that a re-lettered/shuffled variant of the
# same stem is correctly treated as a DIFFERENT item (this matters for the
# planned option-randomization ablation).
UID_FIELDS = {
    "entailment": ["statement"],
    "mcq": ["problem", "option_a", "option_b", "option_c", "option_d"],
    "word_problem": ["problem"],
    "visual_problem": ["problem"],
}


def _norm_header(name: str) -> str:
    s = str(name).replace("\ufeff", "").strip().lower()
    s = re.sub(r"[\s\-.]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def resolve_columns(df: pd.DataFrame, question_type: str):
    """Returns (canonical_name -> actual_df_column) for everything we can find.

    A canonical name is only mapped to a column if that column is not already
    claimed by a higher-priority canonical name. Priority = order of the alias
    list, so `statement` prefers a real `statement` column and only falls back
    to `Problem_Text_BN` when there isn't one.
    """
    by_norm = {}
    for col in df.columns:
        by_norm.setdefault(_norm_header(col), col)

    mapping = {}
    claimed = set()

    # Resolve the required columns first so they win any contested alias.
    order = list(REQUIRED_CANONICAL[question_type])
    order += [c for c in COLUMN_ALIASES if c not in order]

    for canonical in order:
        for alias in COLUMN_ALIASES.get(canonical, []):
            actual = by_norm.get(alias)
            if actual is not None and actual not in claimed:
                mapping[canonical] = actual
                claimed.add(actual)
                break
    return mapping


def validate_columns(mapping: dict, question_type: str, csv_path: str, df: pd.DataFrame):
    missing = [c for c in REQUIRED_CANONICAL[question_type] if c not in mapping]
    if missing:
        raise ValueError(
            f"{csv_path}: could not resolve required column(s) {missing} for "
            f"question_type={question_type}.\n"
            f"  CSV headers found : {list(df.columns)}\n"
            f"  Accepted spellings: "
            + "; ".join(f"{c} <- {COLUMN_ALIASES[c]}" for c in missing)
        )


# ---------------------------------------------------------------------------
# Content-derived stable IDs
# ---------------------------------------------------------------------------
_BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def _canonical_text(value) -> str:
    """Aggressively normalized text for hashing. The goal is that cosmetic
    edits (whitespace, Bangla vs ASCII digits, unicode composition) do NOT
    change the uid, while a genuine content change DOES."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    s = unicodedata.normalize("NFKC", str(value))
    s = s.translate(_BANGLA_DIGITS)
    s = re.sub(r"\s+", " ", s)
    return s.strip().casefold()


def compute_uid(row, mapping: dict, question_type: str) -> str:
    parts = []
    for canonical in UID_FIELDS[question_type]:
        col = mapping.get(canonical)
        parts.append(_canonical_text(row[col]) if col else "")
    payload = f"{question_type}\x1f" + "\x1f".join(parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def attach_uids(df: pd.DataFrame, mapping: dict, question_type: str) -> pd.DataFrame:
    """Adds a `uid` column. Exact-duplicate rows (same hashed content) get a
    `#2`, `#3`, ... suffix so uids stay unique within the file -- otherwise
    resume would treat two genuinely separate rows as one unit of work."""
    df = df.copy()
    uids = [compute_uid(row, mapping, question_type) for _, row in df.iterrows()]
    seen = {}
    unique = []
    for u in uids:
        seen[u] = seen.get(u, 0) + 1
        unique.append(u if seen[u] == 1 else f"{u}#{seen[u]}")
    df["uid"] = unique
    n_dupes = sum(1 for u in unique if "#" in u)
    if n_dupes:
        print(f"  NOTE: {n_dupes} row(s) have content identical to an earlier "
              f"row; disambiguated with a #N suffix on the uid.")
    return df


def load_dataset(csv_path: str, question_type: str, limit=None):
    """Read a task CSV, resolve its columns, and attach stable uids.

    Returns (df_with_uid, column_mapping).
    """
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    if limit:
        df = df.head(limit).copy()

    mapping = resolve_columns(df, question_type)
    validate_columns(mapping, question_type, csv_path, df)
    df = attach_uids(df, mapping, question_type)

    resolved = ", ".join(f"{k}<-'{v}'" for k, v in sorted(mapping.items())
                         if k in REQUIRED_CANONICAL[question_type])
    print(f"  Columns resolved: {resolved}")
    return df, mapping


def get(row, mapping: dict, canonical: str, default=None):
    """Read a canonical field off a row, or `default` if that column is absent."""
    col = mapping.get(canonical)
    if col is None:
        return default
    value = row[col]
    if isinstance(value, float) and pd.isna(value):
        return default
    return value