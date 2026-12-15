"""
Explain WHY a run scored the way it did, from its raw output CSV.

Use this whenever accuracy looks impossible -- especially 0.0000, which on a
binary task is far less likely than a coin flip and almost always means the
pipeline failed rather than the model being wrong.

    python3 scripts/diagnose_run.py model_raw_output/paligemma2_10b_entailment_raw.csv
    python3 scripts/diagnose_run.py model_raw_output/*.csv
"""

import glob
import os
import sys

import pandas as pd


def diagnose(path: str):
    df = pd.read_csv(path)
    print("=" * 78)
    print(f"{os.path.basename(path)}   rows={len(df)}")
    print("=" * 78)
    if df.empty:
        print("  EMPTY FILE")
        return

    if "extraction_status" in df.columns:
        print("  extraction_status:", dict(df["extraction_status"].value_counts(dropna=False)))
    if "match_status" in df.columns:
        print("  match_status     :", dict(df["match_status"].value_counts(dropna=False)))
    if "correct" in df.columns:
        print(f"  accuracy         : {df['correct'].mean():.4f}")

    # pandas 3 preserves NA through astype(str), and an empty cell round-trips
    # as NaN -- fillna FIRST or every length statistic becomes NaN.
    raw = df["model_raw_output"].fillna("").astype(str).fillna("")
    n_err = raw.str.startswith("[ERROR]").sum()
    n_oom = raw.str.startswith("[OOM_ERROR]").sum()
    n_empty = (raw.str.strip() == "").sum()
    lengths = raw.str.len()
    print(f"  raw output       : {n_err} [ERROR], {n_oom} [OOM_ERROR], "
          f"{n_empty} empty | length min={lengths.min()} "
          f"median={int(lengths.median())} max={lengths.max()}")

    if "n_new_tokens" in df.columns and df["n_new_tokens"].notna().any():
        tok = df["n_new_tokens"].dropna()
        print(f"  tokens generated : min={tok.min():.0f} median={tok.median():.0f} "
              f"max={tok.max():.0f}")

    print()
    # --- verdict ---------------------------------------------------------
    if n_err or n_oom:
        print("  >>> VERDICT: PIPELINE FAILURE, not a model result.")
        print("      Every one of these raised inside adapter.run_inference() and")
        print("      was caught and stored. The distinct errors were:")
        for msg, count in raw[raw.str.startswith(("[ERROR]", "[OOM_ERROR]"))] \
                .value_counts().head(5).items():
            print(f"        {count:>5}x  {msg[:180]}")
        print("      Fix run_inference() in that adapter. Do NOT report these numbers.")
    elif n_empty == len(df):
        print("  >>> VERDICT: the model generated NOTHING for every prompt.")
        print("      Usually a prompt-format problem (wrong template / missing")
        print("      required prefix) or the prompt slice removing all new tokens.")
    elif lengths.median() < 5:
        print("  >>> VERDICT: outputs are near-empty.")
        print("      For a prefix-LM like PaliGemma this usually means the prompt")
        print("      format is out of distribution -- it emits an immediate EOS.")
    else:
        parsed = df["extraction_status"].astype(str).str.startswith("ok").sum() \
            if "extraction_status" in df.columns else None
        if parsed == 0:
            print("  >>> VERDICT: the model generated text, but NOTHING parsed.")
            print("      The model is ignoring the required 'Answer:' contract.")
            print("      That is a real finding, but check the samples below to")
            print("      confirm the answer genuinely isn't there.")
        else:
            print("  >>> VERDICT: generation and parsing both worked. The score")
            print("      reflects the model's actual answers.")

    print()
    print("  --- first 3 raw outputs ---")
    for _, row in df.head(3).iterrows():
        print(f"  [{row.get('prompt_type')}] pred={row.get('predicted_answer')!r} "
              f"gold={row.get('gold_answer')!r} status={row.get('extraction_status')!r}")
        print(f"      prompt[:100]: {str(row.get('problem'))[:100]!r}")
        print(f"      raw[:300]   : {str(row.get('model_raw_output'))[:300]!r}")
        print()


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    paths = []
    for arg in sys.argv[1:]:
        paths.extend(sorted(glob.glob(arg)) or [arg])
    for path in paths:
        if not os.path.isfile(path):
            print(f"not found: {path}")
            continue
        diagnose(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())