"""
Regression tests for the Pass-1 scoring fixes.

Every case here is derived from a bug found in the audit (B4-B16). Each test
carries the bug ID so a future regression tells you exactly what broke.

Run with:      python -m pytest tests/ -q
Or without pytest:   python tests/test_scoring.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from common.answer_match import (          # noqa: E402
    _strip_units,
    evaluate_to_float,
    match_status,
    normalize_for_exact,
    tolerances_for,
)
from common.extraction import (            # noqa: E402
    extract_entailment,
    extract_mcq,
    extract_word_problem_answer,
    normalize_gold_entailment,
    normalize_gold_mcq,
    split_thinking,
)
from common.metrics import compute_metrics, majority_baseline   # noqa: E402
from common import schema                  # noqa: E402

OPTIONS = {"A": "3", "B": "4", "C": "4.5", "D": "5.5"}


# ===========================================================================
# B4 -- answer region must not jump to a trailing "final answer" mention
# ===========================================================================
def test_b4_trailing_marker_does_not_steal_region():
    text = "Reasoning: ...\nAnswer: 42 cm\n\nThis is the final answer."
    assert extract_word_problem_answer(text)[0] == "42 cm"


def test_b4_bangla_marker_not_matched_inside_longer_word():
    # "উত্তরটি" contains "উত্তর"; the old rfind matched it and returned junk.
    text = "Reasoning: ...\nউত্তর: ৪২\n\nএই উত্তরটি সঠিক।"
    assert extract_word_problem_answer(text)[0] == "42"


def test_b4_last_real_marker_wins_over_earlier_one():
    text = "Answer: 10\nOn reflection that was wrong.\nAnswer: 20"
    assert extract_word_problem_answer(text)[0] == "20"


# ===========================================================================
# B5 -- entailment must not scan the whole text forward
# ===========================================================================
def test_b5_refuted_hypothesis_does_not_win():
    text = ("Reasoning: One might think this is False, but actually it holds.\n"
            "Answer: হ্যাঁ, সত্য\n\nএই উত্তরটি সঠিক।")
    assert extract_entailment(text)[0] == "True"


def test_b5_english_refutation_pattern():
    text = ("Reasoning: The claim is False at first glance. However it is correct.\n"
            "Answer: Correct")
    assert extract_entailment(text)[0] == "True"


def test_b5_plain_true_and_false_still_work():
    assert extract_entailment("Answer: True")[0] == "True"
    assert extract_entailment("Answer: False")[0] == "False"
    assert extract_entailment("উত্তর: মিথ্যা")[0] == "False"


def test_b5_no_answer_at_all_reports_status_not_a_guess():
    predicted, status = extract_entailment("Reasoning: blah blah truncated mid-")
    assert predicted is None
    assert status == "no_answer_marker"


# ===========================================================================
# B6 -- unit stripping must respect word boundaries
# ===========================================================================
def test_b6_unit_words_do_not_eat_real_words():
    for word in ["orthocenter", "Origin", "normal form", "parameter",
                 "coordinate", "corner", "centroid"]:
        assert _strip_units(word).strip() == word, f"{word!r} was mangled"


def test_b6_real_units_are_still_stripped():
    assert match_status("10 cm", "10") == "correct"
    assert match_status("90 degrees", "90") == "correct"
    assert match_status("7 সেমি", "7") == "correct"


# ===========================================================================
# B7 -- exact string equality + equation equivalence
# ===========================================================================
def test_b7_identical_equations_are_correct_not_unparseable():
    for equation in ["y - 2 = 0", "x² + y² - 4x - 6y + 4 = 0",
                     "4x + y - 2 = 0", "y = kx + 2k - k³", "13x - y + 83 = 0"]:
        assert match_status(equation, equation) == "correct", equation


def test_b7_equivalent_equation_forms_match():
    assert match_status("y = 2 - 4x", "4x + y - 2 = 0") == "correct"
    assert match_status("8x + 2y - 4 = 0", "4x + y - 2 = 0") == "correct"
    assert match_status("x^2+y^2-4x-6y+4=0", "x² + y² - 4x - 6y + 4 = 0") == "correct"


def test_b7_different_equations_are_incorrect():
    assert match_status("x + 2y - 7 = 0", "x + 2y - 8 = 0") == "incorrect"
    assert match_status("y - 3 = 0", "y - 2 = 0") == "incorrect"


def test_b7_non_numeric_identical_strings_match():
    assert match_status("AQ : QC", "AQ : QC") == "correct"


# ===========================================================================
# B10 / B11 -- MCQ letter extraction
# ===========================================================================
def test_b10_lowercase_option_letters():
    for text, expected in [("Answer: c", "C"), ("Answer: c) 4.5", "C"),
                           ("Answer: (b)", "B"), ("Answer: d.", "D")]:
        assert extract_mcq(text, {"options": OPTIONS})[0] == expected, text


def test_b10_markdown_and_bangla_labels():
    assert extract_mcq("Answer: **C**", {"options": OPTIONS})[0] == "C"
    assert extract_mcq("Answer: option (গ)", {"options": OPTIONS})[0] == "C"
    assert extract_mcq("উত্তর: ঘ", {"options": OPTIONS})[0] == "D"


def test_b11_vertex_labels_are_not_mistaken_for_options():
    # No option letter is stated; the old bare [ABCD] scan returned 'A'/'B'/'C'.
    text = "Answer: The perpendicular from A meets BC at D"
    predicted, _ = extract_mcq(text, {"options": {"A": "x", "B": "y",
                                                  "C": "z", "D": "w"}})
    assert predicted is None


def test_b11_value_answer_maps_back_to_a_letter():
    assert extract_mcq("Answer: 4.5", {"options": OPTIONS})[1] == "ok_via_value"
    assert extract_mcq("Answer: 4.5", {"options": OPTIONS})[0] == "C"
    assert extract_mcq("Answer: The length AD equals 5.5",
                       {"options": OPTIONS})[0] == "D"


def test_b11_ambiguous_value_is_refused():
    ambiguous = {"A": "5", "B": "5", "C": "6", "D": "7"}
    assert extract_mcq("Answer: 5", {"options": ambiguous})[0] is None


def test_b11_explicit_letter_beats_vertex_noise():
    text = "Reasoning: In triangle ABC, AD is a median.\nAnswer: B"
    assert extract_mcq(text, {"options": OPTIONS})[0] == "B"


# ===========================================================================
# B12 -- newline immediately after the colon
# ===========================================================================
def test_b12_newline_after_colon():
    assert extract_word_problem_answer("Reasoning: ...\nAnswer:\n42")[0] == "42"
    assert extract_mcq("Reasoning: ...\nAnswer:\nC", {"options": OPTIONS})[0] == "C"


# ===========================================================================
# B13 -- markdown / LaTeX wrappers
# ===========================================================================
def test_b13_markdown_and_latex_wrappers():
    assert match_status("**42**", "42") == "correct"
    assert match_status(r"\boxed{42}", "42") == "correct"
    assert match_status("$7.96$", "7.96") == "correct"
    assert extract_word_problem_answer("Answer: **42**")[0] == "42"


def test_b13_exponent_asterisks_survive_markdown_cleanup():
    # "2**3" is exponentiation, not markdown bold.
    assert evaluate_to_float("2**3") == 8.0


# ===========================================================================
# B14 -- tolerance derived from the gold's own precision
# ===========================================================================
def test_b14_loose_matches_are_now_rejected():
    assert match_status("100", "100.9") == "incorrect"
    assert match_status("0", "0.019") == "incorrect"
    assert match_status("5", "5.02") == "incorrect"


def test_b14_gold_rounding_is_still_absorbed():
    assert match_status("7.9577", "7.96") == "correct"       # gold rounded to 2dp
    assert match_status("9.42477", "9.425") == "correct"     # 3dp
    assert match_status("50.26548", "50.2656") == "correct"  # 4dp, gold off by 1ulp


def test_b14_symbolic_golds_are_compared_tightly():
    assert match_status("3.4641016", "2√3") == "correct"
    assert match_status("3.5", "2√3") == "incorrect"


def test_b14_tolerance_scales_with_gold_decimals():
    assert tolerances_for("13")[1] < tolerances_for("13.5")[1]
    assert tolerances_for("13.5")[1] > tolerances_for("13.5000")[1]


# ===========================================================================
# other preserved semantics
# ===========================================================================
def test_ratios_coordinates_and_categories_still_match():
    assert match_status("1 : 4", "1/4") == "correct"
    assert match_status("(4,2)", "(4, 2)") == "correct"
    assert match_status("সমকোণী ত্রিভুজ", "right-angled triangle") == "correct"
    assert match_status("rectangle", "square") == "incorrect"


def test_unparseable_is_not_silently_incorrect():
    assert match_status("I cannot solve this", "42") == "unparseable"
    assert match_status(None, "42") == "unparseable"


# ===========================================================================
# B8 -- metrics must not crash on an unusable gold
# ===========================================================================
def _rec(gold, pred, status, em=None):
    return {"gold_answer": gold, "predicted_answer": pred,
            "match_status": status, "exact_match": em,
            "extraction_status": "ok", "correct": status == "correct"}


def test_b8_invalid_gold_does_not_raise():
    records = [_rec("A", "A", "correct"), _rec("B", "C", "incorrect"),
               _rec(None, "B", "unparseable"), _rec("C", None, "unparseable")]
    out = compute_metrics(records, labels=["A", "B", "C", "D"])
    assert out["n_samples"] == 4
    assert out["n_invalid_gold"] == 1
    assert 0.0 <= out["f1_macro"] <= 1.0


def test_b8_macro_f1_is_sane_on_a_clean_set():
    records = [_rec("True", "True", "correct"), _rec("True", "False", "incorrect"),
               _rec("False", "False", "correct"), _rec("False", "False", "correct")]
    out = compute_metrics(records, labels=["True", "False"])
    assert abs(out["accuracy"] - 0.75) < 1e-9


# ===========================================================================
# B9 -- majority baseline must be reported
# ===========================================================================
def test_b9_majority_baseline():
    records = [_rec("True", "True", "correct")] * 70 + \
              [_rec("False", "True", "incorrect")] * 30
    out = majority_baseline(records)
    assert out["majority_label"] == "True"
    assert abs(out["majority_baseline_accuracy"] - 0.70) < 1e-9


# ===========================================================================
# gold normalization
# ===========================================================================
def test_numpy_bool_gold_is_normalized():
    try:
        import numpy as np
    except ImportError:
        return
    assert normalize_gold_entailment(np.bool_(True)) == "True"
    assert normalize_gold_entailment(np.bool_(False)) == "False"


def test_mcq_gold_normalization_is_forgiving():
    for raw, expected in [("A", "A"), (" b ", "B"), ("(C)", "C"),
                          ("d.", "D"), ("ক", "A"), ("nonsense", None)]:
        assert normalize_gold_mcq(raw) == expected, raw


# ===========================================================================
# B1 / B2 -- schema aliasing and stable uids
# ===========================================================================
def test_b1_column_aliases_resolve():
    import pandas as pd
    df = pd.DataFrame({
        "ID": [1], "Class": ["ssc"], "Type": ["geometry"], "Category": ["mcq"],
        "Problem_Text_BN": ["প্রশ্ন"], "option-A": ["3"], "option-B": ["4"],
        "option-C": ["4.5"], "option-D": ["5.5"], "Answer": ["C"],
    })
    mapping = schema.resolve_columns(df, "mcq")
    schema.validate_columns(mapping, "mcq", "<test>", df)
    assert mapping["problem"] == "Problem_Text_BN"
    assert mapping["option_a"] == "option-A"
    assert mapping["answer"] == "Answer"
    assert mapping["source_id"] == "ID"


def test_b2_uid_is_content_derived_and_order_independent():
    import pandas as pd
    a = pd.DataFrame({"Problem_Text_BN": ["প্রশ্ন এক", "প্রশ্ন দুই"],
                      "Answer": ["1", "2"]})
    b = pd.DataFrame({"Problem_Text_BN": ["প্রশ্ন দুই", "প্রশ্ন এক"],
                      "Answer": ["2", "1"]})
    ma = schema.resolve_columns(a, "word_problem")
    mb = schema.resolve_columns(b, "word_problem")
    ua = schema.attach_uids(a, ma, "word_problem")
    ub = schema.attach_uids(b, mb, "word_problem")
    assert ua.loc[0, "uid"] == ub.loc[1, "uid"]
    assert ua.loc[1, "uid"] == ub.loc[0, "uid"]


def test_b2_cosmetic_edits_do_not_change_the_uid():
    import pandas as pd
    a = pd.DataFrame({"Problem_Text_BN": ["ত্রিভুজের ক্ষেত্রফল ১২ বর্গ সেমি"], "Answer": ["1"]})
    b = pd.DataFrame({"Problem_Text_BN": ["ত্রিভুজের  ক্ষেত্রফল 12 বর্গ সেমি "], "Answer": ["1"]})
    ma = schema.resolve_columns(a, "word_problem")
    mb = schema.resolve_columns(b, "word_problem")
    ua = schema.attach_uids(a, ma, "word_problem").loc[0, "uid"]
    ub = schema.attach_uids(b, mb, "word_problem").loc[0, "uid"]
    assert ua == ub


def test_b1_missing_column_error_is_actionable():
    import pandas as pd
    df = pd.DataFrame({"foo": [1], "bar": [2]})
    mapping = schema.resolve_columns(df, "mcq")
    try:
        schema.validate_columns(mapping, "mcq", "bad.csv", df)
    except ValueError as exc:
        assert "option_a" in str(exc) and "Accepted spellings" in str(exc)
    else:
        raise AssertionError("expected ValueError")


# ===========================================================================
# <think> handling
# ===========================================================================
def test_split_thinking_variants():
    assert split_thinking("<think>abc</think>Answer: True")[1] == "Answer: True"
    # opening tag eaten by skip_special_tokens
    assert split_thinking("abc</think>Answer: True")[1] == "Answer: True"
    # no tags at all
    assert split_thinking("Answer: True")[1] == "Answer: True"
    # truncated mid-thought -> trace kept, final text empty
    trace, final = split_thinking("<think>reasoning that never closed")
    assert final == "<think>reasoning that never closed"


# ===========================================================================
# B2 (v2.1) -- \boxed{} answers (Qwen2.5-VL / Pixtral) were extracted as "\["
# ===========================================================================
def test_b2_boxed_word_problem_after_latex_delimiter():
    text = "steps...\n### Final Answer:\n\\[\n\\boxed{10}\n\\]"
    assert extract_word_problem_answer(text) == ("10", "ok_boxed")


def test_b2_boxed_nested_braces_frac():
    text = "### Final Answer:\n\\[\n\\boxed{\\frac{1}{4}}\n\\]"
    assert extract_word_problem_answer(text)[0] == "1/4"


def test_b2_boxed_last_box_wins():
    text = "first try \\boxed{3} ... corrected: \\boxed{5}"
    assert extract_word_problem_answer(text)[0] == "5"


def test_b2_latex_delimiter_line_is_never_the_answer():
    text = "Answer:\n\\[\nx = 7\n\\]"
    assert extract_word_problem_answer(text)[0] == "x = 7"


def test_b2_boxed_mcq_letter():
    assert extract_mcq("thus \\boxed{C}", {"options": OPTIONS}) == ("C", "ok_boxed")
    assert extract_mcq("thus \\boxed{\\text{B}}", {"options": OPTIONS})[0] == "B"
    assert extract_mcq("thus \\boxed{(গ)}", {"options": OPTIONS})[0] == "C"


# ===========================================================================
# B16 (v2.1) -- Bangla option letter matched INSIDE a Bangla word
#               ("Answer: **C) সম্পূরক কোণ**" -> 'A' via the ক in কোণ)
# ===========================================================================
def test_b16_bold_letter_with_bangla_option_text():
    assert extract_mcq("Answer: **C) সম্পূরক কোণ**", {"options": OPTIONS})[0] == "C"


def test_b16_bangla_letter_still_works_standalone():
    assert extract_mcq("উত্তর: গ) 4", {"options": OPTIONS})[0] == "C"
    assert extract_mcq("Answer: (খ)", {"options": OPTIONS})[0] == "B"


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            passed += 1
        except Exception as exc:                                  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}\n      {type(exc).__name__}: {exc}")
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)