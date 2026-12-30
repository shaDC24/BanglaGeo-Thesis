"""
The ONE main loop, shared by every (model x question_type) combination.

STRUCTURE
---------
`run_model_batch()` loads a model ONCE and iterates every question_type
against it:

    load gemma  -> entailment, mcq, word_problem, visual_problem  -> unload

A failure in one task is caught and reported, then the batch moves on with the
model still resident -- one bad CSV no longer wastes a five-minute load.

Handles: dataset loading via the schema layer, prompt building (including
diagram images and perception text for visual_problem), inference dispatch,
<think> stripping, answer extraction, scoring, resume/checkpoint, OOM safety,
and metrics output.
"""

import gc
import tempfile
import os
import traceback

import pandas as pd

try:
    from PIL import Image as _PILImage
    _PIL_AVAILABLE = True
except ImportError:
    _PILImage = None
    _PIL_AVAILABLE = False

try:
    import torch
    _OOM_ERROR = torch.cuda.OutOfMemoryError
except ImportError:   # lets prompts/extraction/metrics/resume be tested off-GPU
    torch = None
    _OOM_ERROR = RuntimeError

from common import deps, schema
from common.extraction import (
    EXTRACTORS,
    GOLD_NORMALIZERS,
    SCORING_VERSION,
    exact_match_flag,
    get_status,
    split_thinking,
)
from common.metrics import compute_metrics_table, majority_baseline
from common.prompts import build_messages

SAVE_EVERY_N = 10
EMPTY_CACHE_EVERY_N = 25

# Abort a task after this many CONSECUTIVE calls that raised inside
# adapter.run_inference(). Every exception is caught and stored as "[ERROR] ..."
# so one bad row cannot kill a run -- but that same safety net will happily
# record 300 identical failures and report 0.0000 accuracy as if the model had
# answered everything wrong. This is what caught the PaliGemma
# "`images` are expected" bug in 8 calls instead of 900.
MAX_CONSECUTIVE_ERRORS = 8

# Minimum generation budget for the explicit Bangla-reasoning prompts when an
# adapter borrows another prompt's budget (see resolve_max_new_tokens).
BANGLA_REASONING_MIN_NEW_TOKENS = 2048

# Visual prompt types are all chain-of-thought, so when an adapter's budget
# table predates visual_problem we reuse its CoT budget rather than crashing.
# Zero-shot ("_zs") variants are answer-only, so they prefer the adapter's
# zero_shot budget; bangla variants prefer the bangla budget. cot/zero_shot/
# bangla are always tried as a last resort so a missing key never crashes a
# run -- every adapter declares those three (enforced by ModelAdapter).
_PROMPT_BUDGET_FALLBACK = {
    "diagram": ("cot", "bangla", "zero_shot"),
    "perception": ("cot", "bangla", "zero_shot"),
    "diagram_perception": ("cot", "bangla", "zero_shot"),
    "diagram_zs": ("zero_shot", "cot", "bangla"),
    "perception_zs": ("zero_shot", "cot", "bangla"),
    "diagram_perception_zs": ("zero_shot", "cot", "bangla"),
    "diagram_bangla": ("bangla", "cot", "zero_shot"),
    "perception_bangla": ("bangla", "cot", "zero_shot"),
    "diagram_perception_bangla": ("bangla", "cot", "zero_shot"),
    "bangla_reasoning": ("bangla", "cot", "zero_shot"),
    "diagram_bangla_reasoning": ("bangla", "cot", "zero_shot"),
    "perception_bangla_reasoning": ("perception_bangla", "bangla", "cot", "zero_shot"),
    "diagram_perception_bangla_reasoning": ("diagram_perception_bangla", "bangla", "cot", "zero_shot"),
}
_BUDGET_WARNED = set()

# Prompt types that need the diagram image injected into the message.
# Must include every prompt_type whose name starts with "diagram" -- the zs
# and bangla diagram variants were added to PROMPT_TYPES_BY_QUESTION_TYPE in
# common/prompts.py but this set was never updated, so those rows were
# silently running as text-only (no image attached) despite the prompt text
# claiming "Diagram: [see attached image]".
_IMAGE_PROMPT_TYPES = {
    "diagram", "diagram_perception",
    "diagram_zs", "diagram_perception_zs",
    "diagram_bangla", "diagram_perception_bangla",
    "diagram_bangla_reasoning", "diagram_perception_bangla_reasoning",
}

RESULT_COLUMNS = [
    "uid", "source_id", "row_index", "class_level", "topic", "category",
    "prompt_type", "problem", "options", "diagram_image_path", "perception",
    "model_raw_output", "thinking_trace",
    "predicted_answer", "gold_answer", "extraction_status", "match_status",
    "exact_match", "correct", "n_new_tokens", "max_new_tokens", "scoring_version",
]


class Task:
    """One (question_type, csv) unit of work against an already-loaded model.

    ``prompt_types`` is the list of prompt strategies to run for this task.
    When None the caller (run_model_batch) falls back to the batch-level list,
    which preserves backwards compatibility with existing callers.
    """

    def __init__(self, question_type, csv_path, out_path, metrics_out_path,
                 prompt_types=None, pairs=None):
        if question_type not in schema.REQUIRED_CANONICAL:
            raise ValueError(f"question_type must be one of "
                             f"{list(schema.REQUIRED_CANONICAL)}, got {question_type!r}")
        self.question_type = question_type
        self.csv_path = csv_path
        self.out_path = out_path
        self.metrics_out_path = metrics_out_path
        self.prompt_types = prompt_types  # None = defer to run_model_batch default
        self.pairs = pairs  # run only these (uid, prompt_type) pairs; None = all

    def __repr__(self):
        return f"Task({self.question_type}, {self.csv_path})"


# ---------------------------------------------------------------------------
# preflight / environment
# ---------------------------------------------------------------------------
def preflight(adapter, model_name: str):
    """Fail fast with an actionable message rather than an ImportError raised
    from deep inside transformers' lazy sub-processor construction."""
    deps.check(adapter, model_name, strict=True)


def _print_env(model_name: str):
    """Log the versions that actually matter, so a log file is self-diagnosing."""
    lines = []
    for module in ("torch", "transformers", "bitsandbytes", "accelerate",
                   "torchvision", "numpy"):
        try:
            lines.append(f"{module}=={__import__(module).__version__}")
        except Exception:                                       # noqa: BLE001
            lines.append(f"{module}=<absent>")
    print(f"[{model_name}] env: " + "  ".join(lines), flush=True)


def resolve_max_new_tokens(adapter, model_name, prompt_type):
    """adapter.MAX_NEW_TOKENS_BY_PROMPT[prompt_type], with a documented fallback.

    Every adapter declares {"zero_shot", "cot", "bangla"}. Adding
    visual_problem introduced three more prompt types, and a bare dict lookup
    raises KeyError: 'diagram' on the very first visual row -- in all 10
    adapters at once. Falling back to the CoT budget keeps the roster working
    without editing ten files, and warns once per (model, prompt_type) so the
    substitution is never silent.
    """
    budgets = adapter.MAX_NEW_TOKENS_BY_PROMPT
    if prompt_type in budgets:
        return budgets[prompt_type]
    for candidate in _PROMPT_BUDGET_FALLBACK.get(prompt_type, ()):
        if candidate in budgets:
            budget = budgets[candidate]
            # Explanations written in Bangla need several times more tokens than
            # English, so a borrowed 900-token budget truncates them (Kimi:
            # 67/105 human-eval answers hit 900). Raise borrowed budgets only.
            if prompt_type.endswith("bangla_reasoning"):
                budget = max(budget, BANGLA_REASONING_MIN_NEW_TOKENS)
            key = (model_name, prompt_type)
            if key not in _BUDGET_WARNED:
                _BUDGET_WARNED.add(key)
                print(f"  [warn] {model_name}: MAX_NEW_TOKENS_BY_PROMPT has no "
                      f"'{prompt_type}' entry; using the '{candidate}' budget "
                      f"({budget}). Add '{prompt_type}' to that "
                      f"adapter to set it explicitly.", flush=True)
            return budget
    raise ValueError(
        f"{model_name}: no max_new_tokens for prompt_type={prompt_type!r}. "
        f"Adapter declares {sorted(budgets)}. Add the key to "
        f"models/{model_name}.py."
    )


# ---------------------------------------------------------------------------
# per-row plumbing
# ---------------------------------------------------------------------------
def _load_image(image_path: str, data_dir: str):
    """Load a PIL image from an absolute or data_dir-relative path.
    Returns None (with a warning) if PIL is unavailable or the file is missing."""
    if not _PIL_AVAILABLE:
        print("  WARNING: Pillow not installed -- visual_problem image skipped.",
              flush=True)
        return None
    full = image_path if os.path.isabs(image_path) else os.path.join(data_dir, image_path)
    if not os.path.isfile(full):
        print(f"  WARNING: diagram image not found: {full}", flush=True)
        return None
    return _PILImage.open(full).convert("RGB")


def _problem_and_options(question_type: str, row, mapping):
    if question_type == "entailment":
        return str(schema.get(row, mapping, "statement", "")), None
    if question_type in ("word_problem", "visual_problem"):
        return str(schema.get(row, mapping, "problem", "")), None
    if question_type == "mcq":
        options = {
            "A": schema.get(row, mapping, "option_a"),
            "B": schema.get(row, mapping, "option_b"),
            "C": schema.get(row, mapping, "option_c"),
            "D": schema.get(row, mapping, "option_d"),
        }
        return str(schema.get(row, mapping, "problem", "")), options
    raise ValueError(f"Unknown question_type: {question_type}")


def _gold(question_type: str, row, mapping):
    field = "validity" if question_type == "entailment" else "answer"
    return schema.get(row, mapping, field)


def score_record(question_type: str, record: dict, options=None) -> dict:
    """Extract + score a single record from its stored raw output.

    Split out from the inference loop so `--rescore` can replay it over an
    existing raw CSV without touching a GPU."""
    extractor = EXTRACTORS[question_type]
    raw = record.get("model_raw_output") or ""

    n_new, cap = record.get("n_new_tokens"), record.get("max_new_tokens")
    try:                                     # strings when read back from a CSV
        truncated = float(n_new) >= float(cap)
    except (TypeError, ValueError):
        truncated = False

    if raw.startswith("[OOM_ERROR]") or raw.startswith("[ERROR]"):
        predicted, extraction_status = None, "inference_error"
    else:
        predicted, extraction_status = extractor(
            record.get("_final_text", raw), {"options": options, "truncated": truncated}
        )
        # Distinguish "ran out of tokens" from "refused" / "unparseable".
        if predicted is None and truncated:
            extraction_status = "truncated"

    gold = record.get("gold_answer")
    # a crashed call is not the model's answer, so it is not "incorrect"
    status = ("unparseable" if extraction_status == "inference_error"
              else get_status(question_type, predicted, gold, record.get("problem")))
    record.update({
        "predicted_answer": predicted,
        "extraction_status": extraction_status,
        "match_status": status,
        "exact_match": exact_match_flag(question_type, predicted, gold),
        "correct": status == "correct",
        "scoring_version": SCORING_VERSION,
    })
    return record


# ---------------------------------------------------------------------------
# batch entry point
# ---------------------------------------------------------------------------
def run_model_batch(model_name, adapter, tasks, prompt_types,
                    limit=None, resume=False, rescore=False, no_quant=False):
    """Load `adapter`'s model ONCE, then run every task against it."""
    if no_quant:
        print(f"[{model_name}] --no_quant: QUANT_MODE set to None "
              f"(skips the bitsandbytes import entirely)")
        adapter.QUANT_MODE = None

    for task in tasks:
        for path in (task.out_path, task.metrics_out_path):
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    # --- rescore needs no model at all --------------------------------------
    if rescore:
        summary = []
        for task in tasks:
            try:
                _rescore_task(model_name, adapter, task)
                summary.append((task.question_type, "ok", ""))
            except Exception as exc:                            # noqa: BLE001
                traceback.print_exc()
                summary.append((task.question_type, "FAILED",
                                f"{type(exc).__name__}: {exc}"))
        _print_summary(model_name, summary)
        return summary

    _print_env(model_name)
    preflight(adapter, model_name)

    print(f"[{model_name}] Loading model {adapter.MODEL_ID} "
          f"(quant={adapter.QUANT_MODE}) -- ONCE for all "
          f"{len(tasks)} task(s): {[t.question_type for t in tasks]}", flush=True)
    model, processor = adapter.load_model()
    print(f"[{model_name}] Model loaded.", flush=True)

    summary = []
    try:
        for task in tasks:
            try:
                # Each task may carry its own prompt_types (set by build_tasks
                # in run_experiment.py). Fall back to the batch-level list for
                # backwards-compatible callers that don't set it.
                effective_prompt_types = task.prompt_types or prompt_types
                _run_task(model_name, adapter, model, processor, task,
                          effective_prompt_types, limit, resume)
                summary.append((task.question_type, "ok", ""))
            except Exception as exc:                            # noqa: BLE001
                # One bad task must not waste the model load for the others.
                traceback.print_exc()
                summary.append((task.question_type, "FAILED",
                                f"{type(exc).__name__}: {exc}"))
                gc.collect()
                if torch is not None:
                    torch.cuda.empty_cache()
    finally:
        del model, processor
        gc.collect()
        if torch is not None:
            torch.cuda.empty_cache()
        print(f"[{model_name}] Model unloaded.", flush=True)

    _print_summary(model_name, summary)
    return summary


def _print_summary(model_name, summary):
    print("=" * 72)
    print(f"[{model_name}] TASK SUMMARY")
    for question_type, status, detail in summary:
        print(f"  {question_type:<14} {status}{('  ' + detail) if detail else ''}")
    print("=" * 72, flush=True)


def run_experiment(model_name, adapter, question_type, csv_path, out_path,
                   metrics_out_path, prompt_types, limit=None, resume=False,
                   rescore=False, no_quant=False):
    """Backwards-compatible single-task wrapper."""
    return run_model_batch(
        model_name, adapter,
        [Task(question_type, csv_path, out_path, metrics_out_path)],
        prompt_types, limit=limit, resume=resume, rescore=rescore,
        no_quant=no_quant,
    )


# ---------------------------------------------------------------------------
# one task against an already-loaded model
# ---------------------------------------------------------------------------
def _run_task(model_name, adapter, model, processor, task, prompt_types,
              limit, resume):
    question_type = task.question_type
    tag = f"{model_name}/{question_type}"

    print("-" * 72)
    print(f"[{tag}] Loading {task.csv_path}", flush=True)
    df, mapping = schema.load_dataset(task.csv_path, question_type, limit=limit)

    done_pairs = set()
    results = []
    if resume and os.path.isfile(task.out_path):
        previous = read_checkpoint(task.out_path)
        if previous and "uid" not in previous[0]:
            print("  Existing output has no uid column. Starting fresh.")
        else:
            results = [r for r in previous
                       if str(r.get("scoring_version", SCORING_VERSION)) == SCORING_VERSION]
            if len(results) != len(previous):
                print(f"  Dropping {len(previous)-len(results)} outdated rows. "
                      "Use --rescore to refresh them without model inference.")
            done_pairs = {(r["uid"], r["prompt_type"]) for r in results}
            print(f"  Resuming: {len(done_pairs)} (uid, prompt_type) pairs already done.")

    n_total = len(results)
    n_correct = sum(1 for r in results if r.get("correct") in (True, "True", "TRUE"))
    total_calls = len(df) * len(prompt_types) if task.pairs is None else len(task.pairs)
    consecutive_errors = 0
    first_error = None

    data_dir = os.path.dirname(task.csv_path)

    for idx, row in df.iterrows():
        problem, options = _problem_and_options(question_type, row, mapping)
        gold = GOLD_NORMALIZERS[question_type](_gold(question_type, row, mapping))

        # --- visual_problem: load image and perception once per row ---------
        diagram_image_path = ""
        perception = ""
        image_cache = None

        if question_type == "visual_problem":
            raw_img_path = schema.get(row, mapping, "diagram_image", "")
            if raw_img_path:
                diagram_image_path = str(raw_img_path)
                image_cache = _load_image(diagram_image_path, data_dir)
            raw_perception = schema.get(row, mapping, "perception", "")
            if raw_perception:
                perception = str(raw_perception)

        for prompt_type in prompt_types:
            if (row["uid"], prompt_type) in done_pairs:
                continue
            if task.pairs is not None and (row["uid"], prompt_type) not in task.pairs:
                continue

            image_for_prompt = (
                image_cache
                if (question_type == "visual_problem"
                    and prompt_type in _IMAGE_PROMPT_TYPES)
                else None
            )

            messages = build_messages(
                question_type, prompt_type, problem, options,
                image=image_for_prompt,
                perception=perception,
            )
            max_new_tokens = resolve_max_new_tokens(adapter, model_name, prompt_type)

            n_new_tokens = None
            try:
                generated_text = adapter.run_inference(
                    model, processor, messages, max_new_tokens
                )
                n_new_tokens = getattr(adapter, "last_n_new_tokens", None)
            except _OOM_ERROR as exc:
                generated_text = f"[OOM_ERROR] {exc}"
                gc.collect()
                if torch is not None:
                    torch.cuda.empty_cache()
            except Exception as exc:                            # noqa: BLE001
                generated_text = f"[ERROR] {type(exc).__name__}: {exc}"

            if generated_text.startswith(("[ERROR]", "[OOM_ERROR]")):
                consecutive_errors += 1
                if first_error is None:
                    first_error = generated_text
                if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                    _write(results, task.out_path)
                    raise RuntimeError(
                        f"{MAX_CONSECUTIVE_ERRORS} consecutive inference errors in "
                        f"{tag} -- aborting this task instead of recording "
                        f"{total_calls} identical failures as 0.0000 accuracy.\n"
                        f"  First error: {first_error}\n"
                        f"  Partial output written to {task.out_path}\n"
                        f"  This is an adapter bug, not a model result. Check "
                        f"run_inference() in models/{model_name}.py."
                    )
            else:
                consecutive_errors = 0

            if adapter.IS_THINKING_MODEL:
                thinking_trace, final_text = split_thinking(generated_text)
            else:
                thinking_trace, final_text = "", generated_text

            record = {
                "uid": row["uid"],
                "source_id": schema.get(row, mapping, "source_id", ""),
                "row_index": idx,
                "class_level": schema.get(row, mapping, "class_level", ""),
                "topic": schema.get(row, mapping, "topic", ""),
                "category": schema.get(row, mapping, "category", ""),
                "prompt_type": prompt_type,
                "problem": problem,
                "options": "" if options is None else " | ".join(
                    f"{k}) {v}" for k, v in options.items()
                ),
                "diagram_image_path": diagram_image_path,
                "perception": perception,
                "model_raw_output": generated_text,
                "thinking_trace": thinking_trace,
                "gold_answer": gold,
                "n_new_tokens": n_new_tokens,
                "max_new_tokens": max_new_tokens,
                "_final_text": final_text,
            }
            record = score_record(question_type, record, options)
            record.pop("_final_text", None)
            results.append(record)

            n_total += 1
            n_correct += int(bool(record["correct"]))

            if n_total % 5 == 0:
                print(f"[{tag}] [{n_total}/{total_calls}] "
                      f"running accuracy = {n_correct / n_total:.4f}", flush=True)
            if n_total % SAVE_EVERY_N == 0:
                _write(results, task.out_path)
            if n_total % EMPTY_CACHE_EVERY_N == 0:
                gc.collect()
                if torch is not None:
                    torch.cuda.empty_cache()

    _finish(model_name, question_type, results, task.out_path, task.metrics_out_path)


def _rescore_task(model_name, adapter, task):
    question_type = task.question_type
    if not os.path.isfile(task.out_path):
        raise FileNotFoundError(f"--rescore needs an existing {task.out_path}")

    df, mapping = schema.load_dataset(task.csv_path, question_type)
    prev = pd.read_csv(task.out_path, keep_default_na=False, na_values=[""])
    prev = prev.rename(columns={c: n for c, n in
                                (("Type", "topic"), ("Class", "class_level"),
                                 ("ID", "source_id"))
                                if c in prev.columns and n not in prev.columns})

    options_by_uid, fresh_by_uid = {}, {}
    for _, row in df.iterrows():
        _, options = _problem_and_options(question_type, row, mapping)
        options_by_uid[row["uid"]] = options
        # The CSV is the source of truth: a corrected gold answer or a normalized
        # topic name in the data file must reach the stored outputs on --rescore.
        fresh_by_uid[row["uid"]] = {
            "gold_answer": _gold(question_type, row, mapping),
            "topic": schema.get(row, mapping, "topic", ""),
            "class_level": schema.get(row, mapping, "class_level", ""),
        }

    records, n_gold_changed, n_topic_changed = [], 0, 0
    for record in prev.to_dict("records"):
        record = {k: (None if pd.isna(v) else v) for k, v in record.items()}
        fresh = fresh_by_uid.get(record.get("uid"))
        if fresh:
            new_gold = GOLD_NORMALIZERS[question_type](fresh["gold_answer"])
            if str(new_gold) != str(GOLD_NORMALIZERS[question_type](record.get("gold_answer"))):
                n_gold_changed += 1
            if str(fresh["topic"]) != str(record.get("topic")):
                n_topic_changed += 1
            record["gold_answer"] = fresh["gold_answer"]
            record["topic"] = fresh["topic"]
            if fresh["class_level"] not in (None, ""):
                record["class_level"] = fresh["class_level"]
        record["gold_answer"] = GOLD_NORMALIZERS[question_type](record.get("gold_answer"))
        _, record["_final_text"] = (
            split_thinking(record.get("model_raw_output") or "")
            if adapter.IS_THINKING_MODEL
            else ("", record.get("model_raw_output") or "")
        )
        records.append(score_record(question_type, record,
                                    options_by_uid.get(record.get("uid"))))
    for record in records:
        record.pop("_final_text", None)
    print(f"  [{model_name}/{question_type}] rescore: {len(records)} rows; refreshed from "
          f"{task.csv_path}: {n_gold_changed} gold, {n_topic_changed} topic")
    _finish(model_name, question_type, records, task.out_path, task.metrics_out_path)


def read_checkpoint(path):
    """Preserve leading zeros, UID strings, numeric answers and CSV booleans."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    rows = frame.to_dict("records")
    for row in rows:
        for field in ("correct", "exact_match"):
            if field in row:
                row[field] = {"true": True, "false": False, "1": True, "0": False}.get(
                    row[field].lower())
        for field in ("gold_answer", "predicted_answer"):
            if field in row and row[field] == "":
                row[field] = None
    return rows


def write_csv_atomic(frame, path):
    """Replace a checkpoint only after its complete CSV has been closed."""
    folder = os.path.dirname(path) or "."
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".checkpoint-", delete=False) as tmp:
        name = tmp.name
    try:
        frame.to_csv(name, index=False, encoding="utf-8-sig")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _write(results: list, out_path: str):
    df = pd.DataFrame(results) if results else pd.DataFrame(columns=RESULT_COLUMNS)
    ordered = [c for c in RESULT_COLUMNS if c in df.columns]
    ordered += [c for c in df.columns if c not in ordered and not c.startswith("_")]
    write_csv_atomic(df[ordered], out_path)


def _finish(model_name, question_type, results, out_path, metrics_out_path):
    _write(results, out_path)
    metrics_df = compute_metrics_table(results, question_type)
    write_csv_atomic(metrics_df, metrics_out_path)

    baseline = majority_baseline(results)
    n_total = len(results)
    n_correct = sum(1 for r in results if r.get("correct"))

    print("=" * 72)
    print(f"[{model_name}/{question_type}] Total: {n_total}  "
          f"Correct: {n_correct}  Accuracy: {n_correct / n_total if n_total else 0:.4f}")
    if baseline["majority_baseline_accuracy"] is not None:
        print(f"  Majority-class baseline ('{baseline['majority_label']}'): "
              f"{baseline['majority_baseline_accuracy']:.4f}  "
              f"<- any prompt scoring at or below this has shown no capability")
    print(f"Raw outputs -> {out_path}")
    print(f"Metrics     -> {metrics_out_path}")

    # Both CSVs are already written above. Nothing below this line may raise:
    # a display problem must never mark a COMPLETED task as FAILED, which is
    # exactly what a hard-coded column list did when common/metrics.py and
    # common/runner.py were different versions.
    try:
        overall = metrics_df[metrics_df["group_by"] == "overall"]
        wanted = ["prompt_type", "n_samples", "accuracy", "exact_match_rate",
                  "f1_macro", "auroc_macro", "n_unparseable", "n_truncated"]
        available = [c for c in wanted if c in overall.columns]
        missing = [c for c in wanted if c not in overall.columns]
        if missing:
            print(f"  (summary columns unavailable in this metrics build: "
                  f"{missing} -- full table in {metrics_out_path})")
        print(overall[available].to_string(index=False), flush=True)
    except Exception as exc:                                    # noqa: BLE001
        print(f"  (could not render the summary table: {type(exc).__name__}: "
              f"{exc}; results are still complete in {metrics_out_path})",
              flush=True)

    # A task that produced NO usable prediction is almost never a model that
    # got everything wrong -- on a binary task even random guessing lands ~50%.
    n_error = sum(1 for r in results
                  if r.get("extraction_status") == "inference_error")
    n_parsed = sum(1 for r in results
                   if str(r.get("extraction_status", "")).startswith("ok"))
    if results and n_parsed == 0:
        print("!" * 72)
        print(f"  NOTHING PARSED: 0 of {len(results)} generations yielded an answer.")
        if n_error:
            print(f"  {n_error} of them are inference_error -- every call raised "
                  f"and was caught. Pipeline failure, not a model result.")
        print(f"  Diagnose with:  python3 scripts/diagnose_run.py {out_path}")
        print("!" * 72, flush=True)

    # visual_problem specific: a 'diagram' prompt that ran WITHOUT an image
    # silently becomes a text-only condition, which would quietly invalidate
    # the whole diagram-vs-perception comparison.
    n_missing_img = sum(
        1 for r in results
        if r.get("prompt_type") in _IMAGE_PROMPT_TYPES
        and not r.get("diagram_image_path")
    )
    if n_missing_img:
        print(f"  !! {n_missing_img} row(s) used an IMAGE prompt type with no "
              f"image attached. Those rows are text-only and are NOT comparable "
              f"with the rest of the diagram condition. Check that the "
              f"Diagram_Image paths resolve under {os.path.dirname(out_path) or '.'}/../data/.",
              flush=True)


# ---------------------------------------------------------------------------
# offline verification
# ---------------------------------------------------------------------------
def dry_run(model_name: str, tasks, prompt_types, limit=None):
    """Verify the data contract without loading a model.

    Resolves columns, builds uids, renders every prompt, normalizes every gold
    label, and (for visual_problem) checks that every diagram image resolves.

    ``prompt_types`` is the batch-level fallback; each task's own
    ``task.prompt_types`` takes precedence when set.
    """
    ok = True
    for task in tasks:
        question_type = task.question_type
        effective_prompt_types = task.prompt_types or prompt_types
        print(f"=== DRY RUN: {model_name} / {question_type} / {task.csv_path} ===")
        try:
            df, mapping = schema.load_dataset(task.csv_path, question_type, limit=limit)
        except Exception as exc:                                # noqa: BLE001
            print(f"  FAILED: {type(exc).__name__}: {exc}")
            ok = False
            continue

        print(f"  Rows: {len(df)}   Unique uids: {df['uid'].nunique()}")
        normalize = GOLD_NORMALIZERS[question_type]
        data_dir = os.path.dirname(task.csv_path)
        bad_gold, n_prompts, missing_images, n_with_image = [], 0, [], 0

        for _, row in df.iterrows():
            problem, options = _problem_and_options(question_type, row, mapping)
            if normalize(_gold(question_type, row, mapping)) is None:
                bad_gold.append((row["uid"],
                                 schema.get(row, mapping, "source_id", "?"),
                                 _gold(question_type, row, mapping)))
            perception = ""
            if question_type == "visual_problem":
                raw_p = schema.get(row, mapping, "perception", "")
                perception = str(raw_p) if raw_p else ""
                raw_img = schema.get(row, mapping, "diagram_image", "")
                if raw_img:
                    n_with_image += 1
                    full = (str(raw_img) if os.path.isabs(str(raw_img))
                            else os.path.join(data_dir, str(raw_img)))
                    if not os.path.isfile(full):
                        missing_images.append(full)
                else:
                    missing_images.append(f"<no path in row uid={row['uid']}>")

            for prompt_type in effective_prompt_types:
                msgs = build_messages(question_type, prompt_type, problem, options,
                                      perception=perception)
                assert msgs[0]["content"][-1]["text"], "empty prompt"
                n_prompts += 1

        print(f"  Prompts built OK: {n_prompts} "
              f"({len(df)} rows x {len(effective_prompt_types)} prompt types)")

        if question_type == "visual_problem":
            print(f"  Rows with a Diagram_Image path: {n_with_image}/{len(df)}")
            if missing_images:
                ok = False
                print(f"  !! {len(missing_images)} diagram image(s) DO NOT RESOLVE. "
                      f"The 'diagram' condition would silently run text-only:")
                for path in missing_images[:10]:
                    print(f"       {path}")
                if len(missing_images) > 10:
                    print(f"       ... and {len(missing_images) - 10} more")
            else:
                print("  All diagram images resolve.")

        if bad_gold:
            print(f"  !! {len(bad_gold)} row(s) have a gold label that cannot be "
                  f"normalized -- these will score as 'unparseable':")
            for uid, source_id, raw in bad_gold[:10]:
                print(f"       uid={uid} source_id={source_id} gold={raw!r}")
            if len(bad_gold) > 10:
                print(f"       ... and {len(bad_gold) - 10} more")
        else:
            print("  All gold labels normalize cleanly.")
        print(f"  Sample uid: {df['uid'].iloc[0]}  (stable across row reordering)")
        print("=== DRY RUN OK ===" if ok else "=== DRY RUN HAD PROBLEMS ===", flush=True)
    return ok