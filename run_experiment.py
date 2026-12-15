# """
# Single entrypoint. Loads a model ONCE and runs every requested question_type
# against it (Step 3), instead of one process per (model, question_type).

# Examples
# --------
#     # all three tasks in ONE model load (the normal path)
#     python run_experiment.py --model gemma3_12b \
#         --question_types entailment mcq word_problem

#     # explicit paths for a single task (backwards compatible)
#     python run_experiment.py --model gemma3_12b --question_type mcq \
#         --csv data/mcq_sample.csv \
#         --out model_raw_output/gemma3_12b_mcq_raw.csv \
#         --metrics_out results/gemma3_12b_mcq_metrics.csv

#     # verify the data contract, no GPU, no model load
#     python run_experiment.py --model gemma3_12b \
#         --question_types entailment mcq word_problem --dry_run

#     # re-score stored raw outputs with the current scoring code, no GPU
#     python run_experiment.py --model gemma3_12b \
#         --question_types entailment mcq word_problem --rescore

#     # 5-row smoke test, skips bitsandbytes entirely
#     python run_experiment.py --model gemma3_12b --question_types mcq \
#         --limit 5 --prompts zero_shot --no_quant
# """

# import argparse
# import os
# import sys

# from common.prompts import PROMPT_TYPES, PROMPT_TYPES_BY_QUESTION_TYPE, QUESTION_TYPES
# from common.runner import Task, dry_run, run_model_batch
# from models.registry import MODEL_REGISTRY, get_adapter, get_adapter_meta

# # Default CSV per question_type, used when --csv is not given.
# DEFAULT_CSV = {
#     "entailment": "entailment_sample_100.csv",
#     "mcq": "mcq_sample.csv",
#     "word_problem": "word_problem_sample.csv",
#     "visual_problem": "visual_problem_sample.csv",
# }


# def build_parser():
#     parser = argparse.ArgumentParser(
#         formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__
#     )
#     parser.add_argument("--model", required=True, choices=sorted(MODEL_REGISTRY.keys()))

#     group = parser.add_mutually_exclusive_group(required=True)
#     group.add_argument("--question_types", nargs="+", choices=QUESTION_TYPES,
#                        help="run these tasks against ONE model load")
#     group.add_argument("--question_type", choices=QUESTION_TYPES,
#                        help="single-task form (backwards compatible)")

#     parser.add_argument("--csv", help="single-task only; otherwise --data_dir is used")
#     parser.add_argument("--out", help="single-task only")
#     parser.add_argument("--metrics_out", help="single-task only")

#     parser.add_argument("--data_dir", default="data")
#     parser.add_argument("--out_dir", default="model_raw_output")
#     parser.add_argument("--metrics_dir", default="results")

#     parser.add_argument("--limit", type=int, default=None,
#                         help="debug: only run the first N rows of each task")
#     parser.add_argument("--prompts", nargs="+", choices=PROMPT_TYPES,
#                         default=None,
#                         help="prompt types to run (default: all valid types for the "
#                              "question_type). For visual_problem use: diagram perception "
#                              "diagram_perception. For other types use: zero_shot cot bangla.")
#     parser.add_argument("--resume", action="store_true",
#                         help="skip (uid, prompt_type) pairs already in the output")
#     parser.add_argument("--dry_run", action="store_true",
#                         help="resolve columns, build uids and prompts, then exit")
#     parser.add_argument("--rescore", action="store_true",
#                         help="re-score existing raw outputs; does not load the model")
#     parser.add_argument("--no_quant", action="store_true",
#                         help="load in bf16 instead of 4-bit; skips bitsandbytes "
#                              "(and its slow torch.compile import) entirely")
#     return parser


# def _resolve_prompts(requested, question_type: str) -> list:
#     """Return the prompt types to run for this question_type.

#     If the user passed --prompts, validate each one against the question type's
#     allowed set and exit with a clear error if any are invalid.
#     If --prompts was omitted, return all prompt types valid for this question type.
#     """
#     valid = PROMPT_TYPES_BY_QUESTION_TYPE[question_type]
#     if requested is None:
#         return list(valid)
#     bad = [p for p in requested if p not in valid]
#     if bad:
#         print(
#             f"error: prompt type(s) {bad} are not valid for "
#             f"question_type={question_type!r}. "
#             f"Valid types: {list(valid)}",
#             file=sys.stderr,
#         )
#         sys.exit(2)
#     return [p for p in requested if p in valid]


# def build_tasks(args):
#     if args.question_type:
#         question_types = [args.question_type]
#         if args.csv and (not args.out or not args.metrics_out):
#             print("error: --csv also requires --out and --metrics_out",
#                   file=sys.stderr)
#             sys.exit(2)
#     else:
#         question_types = args.question_types
#         if args.csv or args.out or args.metrics_out:
#             print("error: --csv/--out/--metrics_out only apply to the "
#                   "single --question_type form; use --data_dir/--out_dir/"
#                   "--metrics_dir with --question_types", file=sys.stderr)
#             sys.exit(2)

#     tasks = []
#     for question_type in question_types:
#         csv_path = args.csv or os.path.join(args.data_dir, DEFAULT_CSV[question_type])
#         out_path = args.out or os.path.join(
#             args.out_dir, f"{args.model}_{question_type}_raw.csv")
#         metrics_path = args.metrics_out or os.path.join(
#             args.metrics_dir, f"{args.model}_{question_type}_metrics.csv")
#         prompt_types = _resolve_prompts(args.prompts, question_type)
#         tasks.append(Task(question_type, csv_path, out_path, metrics_path,
#                           prompt_types=prompt_types))
#     return tasks


# def main():
#     args = build_parser().parse_args()
#     tasks = build_tasks(args)

#     if args.dry_run:
#         # Each task already carries its resolved prompt_types.
#         # dry_run uses task.prompt_types directly (runner handles None-fallback).
#         ok = dry_run(args.model, tasks, prompt_types=[], limit=args.limit)
#         sys.exit(0 if ok else 1)

#     # --rescore and --dry_run never touch the GPU, so they use a metadata-only
#     # stub and avoid importing torch / transformers at all.
#     adapter = get_adapter_meta(args.model) if args.rescore else get_adapter(args.model)

#     summary = run_model_batch(
#         model_name=args.model,
#         adapter=adapter,
#         tasks=tasks,
#         prompt_types=[],   # each task carries its own prompt_types; this is the fallback
#         limit=args.limit,
#         resume=args.resume,
#         rescore=args.rescore,
#         no_quant=args.no_quant,
#     )
#     # Non-zero exit if any task failed, so a calling script can flag it.
#     sys.exit(1 if any(s[1] != "ok" for s in summary) else 0)


# if __name__ == "__main__":
#     main()


"""
Single entrypoint. Loads a model ONCE and runs every requested question_type
against it, instead of one process per (model, question_type).

Prompt types are per question_type:

    entailment / mcq / word_problem   zero_shot | cot | bangla | bangla_reasoning
    visual_problem                    diagram | perception | diagram_perception
                                      with suffix _zs, _bangla, _bangla_reasoning
                                      or no suffix (English CoT).

Omit --prompts to run every prompt type valid for each requested question_type.

Examples
--------
    # every text task in ONE model load (the normal path)
    python run_experiment.py --model gemma3_12b \
        --question_types entailment mcq word_problem

    # all four tasks, each with its own prompt types, in ONE model load
    python run_experiment.py --model gemma3_12b \
        --question_types entailment mcq word_problem visual_problem

    # visual only, one condition at a time
    python run_experiment.py --model gemma3_12b \
        --question_types visual_problem --prompts diagram

    # mixed: 'cot' applies to entailment, 'diagram' to visual_problem
    python run_experiment.py --model gemma3_12b \
        --question_types entailment visual_problem --prompts cot diagram

    # explicit paths for a single task (backwards compatible)
    python run_experiment.py --model gemma3_12b --question_type mcq \
        --csv data/mcq_sample.csv \
        --out model_raw_output/gemma3_12b_mcq_raw.csv \
        --metrics_out results/gemma3_12b_mcq_metrics.csv

    # verify the data contract, no GPU, no model load.
    # For visual_problem this ALSO checks every diagram image resolves.
    python run_experiment.py --model gemma3_12b \
        --question_types entailment mcq word_problem visual_problem --dry_run

    # re-score stored raw outputs with the current scoring code, no GPU
    python run_experiment.py --model gemma3_12b \
        --question_types entailment mcq word_problem --rescore

    # 5-row smoke test, skips bitsandbytes entirely
    python run_experiment.py --model gemma3_12b --question_types mcq \
        --limit 5 --prompts zero_shot --no_quant
"""

import argparse
import os
import sys

from common.prompts import PROMPT_TYPES, PROMPT_TYPES_BY_QUESTION_TYPE, QUESTION_TYPES
from common.dataset import find_task_files
from common.runner import Task, dry_run, run_model_batch
from models.registry import MODEL_REGISTRY, get_adapter, get_adapter_meta

# Default CSV per question_type, used when --csv is not given.
DEFAULT_CSV = {
    "entailment": "entailment_sample_100.csv",
    "mcq": "mcq_sample.csv",
    "word_problem": "word_problem_sample.csv",
    "visual_problem": "visual_problem_sample.csv",
}


def _task_files(data_dir):
    """File names for a data folder, found by name (common/dataset.py): a CSV whose name
    starts with the task name, e.g. word_problem_1000.csv. Tasks without such a file
    fall back to the old 100-sample names in DEFAULT_CSV."""
    files, mcq_variants = dict(DEFAULT_CSV), {}
    if not os.path.isdir(data_dir):
        return files, mcq_variants
    present, _ = find_task_files(data_dir)
    for task, path in present.items():
        name = os.path.basename(path)
        if task.startswith("mcq_"):
            mcq_variants[task.split("_", 1)[1]] = name
            if task == "mcq_original":
                files["mcq"] = name
        else:
            files[task] = name
    return files, mcq_variants


def build_parser():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__
    )
    parser.add_argument("--model", required=True, choices=sorted(MODEL_REGISTRY.keys()))

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--question_types", nargs="+", choices=QUESTION_TYPES,
                       help="run these tasks against ONE model load")
    group.add_argument("--question_type", choices=QUESTION_TYPES,
                       help="single-task form (backwards compatible)")

    parser.add_argument("--csv", help="single-task only; otherwise --data_dir is used")
    parser.add_argument("--out", help="single-task only")
    parser.add_argument("--metrics_out", help="single-task only")

    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--out_dir", default="model_raw_output")
    parser.add_argument("--metrics_dir", default="results")

    parser.add_argument("--limit", type=int, default=None,
                        help="debug: only run the first N rows of each task")
    parser.add_argument(
        "--prompts", nargs="+", choices=PROMPT_TYPES, default=None,
        help="prompt types to run. Default: every type valid for each "
             "question_type. Use bangla_reasoning for text and the suffix "
             "_bangla_reasoning for visual tasks to request Bangla explanations.")
    parser.add_argument("--mcq_variants", nargs="+", default=None,
                        help="mcq only: run one task per variant, reading "
                             "<data_dir>/mcq_sample.csv (original) or mcq_sample_<variant>.csv, writing "
                             "<model>_mcq_<variant>_raw.csv / _metrics.csv, "
                             "e.g. --mcq_variants original random")
    parser.add_argument("--resume", action="store_true",
                        help="skip (uid, prompt_type) pairs already in the output")
    parser.add_argument("--dry_run", action="store_true",
                        help="resolve columns, build uids and prompts, check "
                             "diagram images resolve, then exit")
    parser.add_argument("--rescore", action="store_true",
                        help="re-score existing raw outputs; does not load the model")
    parser.add_argument("--no_quant", action="store_true",
                        help="load in bf16 instead of 4-bit; skips bitsandbytes "
                             "(and its slow torch.compile import) entirely")
    return parser


def _resolve_prompts(requested, question_type: str, all_question_types=None) -> list:
    """Prompt types to run for ONE question_type.

    --prompts omitted  -> every prompt type valid for this question_type.
    --prompts given    -> the subset valid HERE. A prompt that is valid for a
                          DIFFERENT requested question_type is filtered out
                          silently; one valid for none of them is a typo.

    The per-type filtering matters: validating the whole --prompts list against
    every question_type would reject a legitimate mixed invocation such as

        --question_types entailment visual_problem --prompts cot diagram

    where 'cot' belongs to entailment and 'diagram' to visual_problem.
    """
    valid = PROMPT_TYPES_BY_QUESTION_TYPE[question_type]
    if requested is None:
        return list(valid)

    # A prompt that fits NONE of the requested question types is a typo.
    scope = all_question_types or [question_type]
    valid_anywhere = set()
    for qtype in scope:
        valid_anywhere.update(PROMPT_TYPES_BY_QUESTION_TYPE[qtype])
    typos = [p for p in requested if p not in valid_anywhere]
    if typos:
        print(f"error: prompt type(s) {typos} are not valid for any of "
              f"{list(scope)}. Valid here: {sorted(valid_anywhere)}",
              file=sys.stderr)
        sys.exit(2)

    resolved = [p for p in requested if p in valid]
    if not resolved:
        print(f"error: none of --prompts {requested} apply to "
              f"question_type={question_type!r}. Valid types: {list(valid)}",
              file=sys.stderr)
        sys.exit(2)
    return resolved


def build_tasks(args):
    if args.question_type:
        question_types = [args.question_type]
        if args.csv and (not args.out or not args.metrics_out):
            print("error: --csv also requires --out and --metrics_out",
                  file=sys.stderr)
            sys.exit(2)
    else:
        question_types = args.question_types
        if args.csv or args.out or args.metrics_out:
            print("error: --csv/--out/--metrics_out only apply to the "
                  "single --question_type form; use --data_dir/--out_dir/"
                  "--metrics_dir with --question_types", file=sys.stderr)
            sys.exit(2)

    task_files, variant_files = _task_files(args.data_dir)
    tasks = []
    for question_type in question_types:
        prompt_types = _resolve_prompts(args.prompts, question_type,
                                        all_question_types=question_types)
        # mcq with variants -> one task per variant, each with its own files
        if question_type == "mcq" and args.mcq_variants and not args.csv:
            for v in args.mcq_variants:
                tasks.append(Task(
                    question_type,
                    os.path.join(args.data_dir, variant_files.get(v) or (
                        "mcq_sample.csv" if v == "original" else f"mcq_sample_{v}.csv")),
                    os.path.join(args.out_dir, f"{args.model}_mcq_{v}_raw.csv"),
                    os.path.join(args.metrics_dir, f"{args.model}_mcq_{v}_metrics.csv"),
                    prompt_types=prompt_types))
            continue
        csv_path = args.csv or os.path.join(args.data_dir, task_files[question_type])
        out_path = args.out or os.path.join(
            args.out_dir, f"{args.model}_{question_type}_raw.csv")
        metrics_path = args.metrics_out or os.path.join(
            args.metrics_dir, f"{args.model}_{question_type}_metrics.csv")
        tasks.append(Task(question_type, csv_path, out_path, metrics_path,
                          prompt_types=prompt_types))
    return tasks


def _describe(tasks):
    """Print what is about to run, so a log line records the exact plan."""
    for task in tasks:
        print(f"  plan: {task.question_type:<15} "
              f"prompts={task.prompt_types}  csv={task.csv_path}")


def main():
    args = build_parser().parse_args()
    tasks = build_tasks(args)
    _describe(tasks)

    # Every Task now carries its own resolved prompt_types, so the batch-level
    # list is only a fallback for callers that build Tasks directly. Passing
    # the union keeps that fallback sane instead of silently empty.
    fallback_prompts = sorted({p for t in tasks for p in t.prompt_types})

    if args.dry_run:
        ok = dry_run(args.model, tasks, fallback_prompts, limit=args.limit)
        sys.exit(0 if ok else 1)

    # --rescore never touches the GPU, so it uses a metadata-only stub and
    # avoids importing torch / transformers at all.
    adapter = get_adapter_meta(args.model) if args.rescore else get_adapter(args.model)

    summary = run_model_batch(
        model_name=args.model,
        adapter=adapter,
        tasks=tasks,
        prompt_types=fallback_prompts,
        limit=args.limit,
        resume=args.resume,
        rescore=args.rescore,
        no_quant=args.no_quant,
    )
    # Non-zero exit if any task failed, so a calling script can flag it.
    sys.exit(1 if any(s[1] != "ok" for s in summary) else 0)


if __name__ == "__main__":
    main()