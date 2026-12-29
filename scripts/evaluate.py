"""Evaluate one local model in its own environment, then export Bangla-only metrics.

Runs the chosen tasks (default: every task with a CSV in data/), with all of their rows.
Writes to outputs/ (see scripts/launch.py for the folder names).

  python scripts/evaluate.py MODEL [--tasks TASK ...]
  python scripts/evaluate.py MODEL --tasks TASK --answers START-END     (part of one task)
  python scripts/evaluate.py --smoke MODEL [--tasks TASK ...]"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image
from common import runner, schema
from common.dataset import TASK_CHOICES, TASK_ORDER, expand_tasks, find_task_files, parse_answers, task_type
from common.metrics import compute_metrics_table
from models.registry import get_adapter
from run_experiment import build_parser, build_tasks
from scripts.launch import DATA, HUMAN, MODELS, PARTS, RAW, RESULTS, SMOKE, claim, successful, wait_for_lock


def plan(model, root, out=RAW, metrics=RESULTS, tasks=None):
    """One Task per chosen task that has a CSV in data/. Chosen tasks without one are skipped."""
    found, _ = find_task_files(str(root / DATA))
    wanted = expand_tasks(tasks) if tasks else list(TASK_ORDER)
    for task in wanted:
        if task not in found:
            print(f"Skipping {task}: no {task}*.csv file in {DATA}/")
    present = {t: found[t] for t in wanted if t in found}
    if not present:
        raise ValueError(f"None of the tasks {' '.join(wanted)} has a CSV file in {root / DATA}.")
    qtypes = list(dict.fromkeys(task_type(t) for t in present))
    argv = ["--model", model, "--data_dir", str(root / DATA),
            "--out_dir", str(root / out), "--metrics_dir", str(root / metrics),
            "--question_types", *qtypes]
    variants = [t.split("_", 1)[1] for t in present if t.startswith("mcq_")]
    if variants:
        argv += ["--mcq_variants", *variants]
    return build_tasks(build_parser().parse_args(argv))


def check_inputs(tasks):
    """Validate before loading weights. Returns the expected (uid, prompt) pairs per output
    file and a fingerprint per output file of its CSV (and diagrams, for VisGeo)."""
    expected, digests = {}, {}
    for task in tasks:
        path = Path(task.csv_path)
        digest = hashlib.sha256(path.read_bytes())
        df, fields = schema.load_dataset(task.csv_path, task.question_type)
        if len(df) == 0:
            raise ValueError(f"{path} has no rows")
        if df.uid.nunique() != len(df):
            raise ValueError(f"{path} has duplicate questions ({len(df) - df.uid.nunique()} repeated)")
        expected[task.out_path] = {(uid, prompt) for uid in df.uid for prompt in task.prompt_types}
        if task.question_type == "visual_problem":
            images = set()
            for _, row in df.iterrows():
                if not str(schema.get(row, fields, "perception", "")).strip():
                    raise ValueError(f"Missing perception for {row.uid}")
                diagram = path.parent / str(schema.get(row, fields, "diagram_image", ""))
                if diagram not in images:
                    digest.update(diagram.read_bytes())
                    with Image.open(diagram) as image:
                        image.load()
                    images.add(diagram)
            print(f"Checked {len(images)} diagrams for {path.name}")
        digests[Path(task.out_path).name] = digest.hexdigest()
        print(f"{path.name}: {len(df)} items x {len(task.prompt_types)} prompts")
    print(f"Target: {sum(map(len, expected.values()))} answers")
    return expected, digests


def check_config(model, root, digests):
    """Refuse to mix answers from different data, prompts or model overrides on resume.
    Each output file is tied to the data file it was made from, so a new task file can
    be added later, but a changed one needs its old outputs moved away first."""
    folder = root / RAW
    folder.mkdir(parents=True, exist_ok=True)
    overrides = {
        "kimi_vl_a3b_instruct": ("KIMI_INSTRUCT_MODEL_ID", "KIMI_MODEL_PATH"),
        "llava_2_8b": ("OV2_MODEL_ID",),
        "minicpmv4_5": ("MINICPM_QUANT_MODE", "MINICPM_ENABLE_THINKING"),
    }.get(model, ())
    config = {"model": model,
              "prompts_sha256": hashlib.sha256((root / "common/prompts.py").read_bytes()).hexdigest(),
              "overrides": {k: os.environ[k] for k in overrides if k in os.environ},
              "data_sha256": {}}
    if model == "minicpmv4_5":
        # Record the quantization actually used (the default changed from bf16 to 4-bit), so a
        # resume never mixes answers from an older bf16 run with new 4-bit answers.
        config["overrides"]["MINICPM_QUANT_MODE"] = (
            os.environ.get("MINICPM_QUANT_MODE") or "4bit").strip().lower()
    path = folder / f"{model}_run.json"
    old = json.loads(path.read_text()) if path.exists() else None
    if old is not None:
        if not isinstance(old.get("data_sha256"), dict):
            raise ValueError(f"{path} is from an older version of this code. "
                             f"Move {model}'s files out of {RAW}/ before running again.")
        for key in ("model", "prompts_sha256", "overrides"):
            if old.get(key) != config[key]:
                raise ValueError(f"The {key.replace('_sha256', '')} changed since {model} started. "
                                 f"Move {model}'s files out of {RAW}/ before running again.")
        config["data_sha256"].update(old["data_sha256"])
    for name, digest in digests.items():
        before = config["data_sha256"].get(name)
        if before is not None and before != digest and (folder / name).exists():
            raise ValueError(f"The data for {RAW}/{name} changed since it was made. Move that file "
                             f"(and its copy in {HUMAN}/) away, then run again.")
        config["data_sha256"][name] = digest
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(config, indent=2))
    tmp.replace(path)


def inspect(task, expected):
    """Retain valid responses, reject ambiguous identity, retry failed/empty rows."""
    path = Path(task.out_path)
    if not path.exists():
        return [], False
    rows = runner.read_checkpoint(path)
    valid = []
    seen = set()
    for r in rows:
        key = r["uid"], r["prompt_type"]
        if key not in expected or key in seen:
            raise ValueError(f"{path}: duplicate or out-of-sample pair {key}. Check the file before resuming.")
        seen.add(key)
        if str(r.get("scoring_version")) != runner.SCORING_VERSION:
            raise ValueError(f"{path}: scoring version changed. Rescore these outputs first.")
        if successful(r):
            valid.append(r)
    print(f"{path.name}: {len(valid)}/{len(expected)} successful, {len(rows)-len(valid)} to retry")
    return valid, len(rows) != len(valid)


def export(task, rows, root):
    """Compute the ALL row again on only the human-evaluation subset."""
    human = root / HUMAN
    bn = [r for r in rows if r["prompt_type"].endswith("bangla_reasoning")]
    for selected, path in ((rows, Path(task.metrics_out_path)),
                           (bn, human / "metrics" / Path(task.metrics_out_path).name)):
        path.parent.mkdir(parents=True, exist_ok=True)
        runner.write_csv_atomic(compute_metrics_table(selected, task.question_type), path)
    runner._write(bn, human / Path(task.out_path).name)
    print(f"Exported {len(bn)} Bangla reasoning rows for {Path(task.out_path).name}")


def start_part(task, full, answers, root):
    """A Task for answers START-END of `task`, with its own output file in outputs/parts/, so
    several ranges can run at once. Answers the main file already has are copied, not redone."""
    first, last = parse_answers(answers)
    df, _ = schema.load_dataset(task.csv_path, task.question_type)
    order = [(uid, prompt) for uid in df.uid for prompt in task.prompt_types]
    if last > len(order):
        raise ValueError(f"--answers {answers}: {Path(task.csv_path).name} has only {len(order)} answers")
    pairs = set(order[first - 1:last])
    folder = root / PARTS
    stem = Path(task.out_path).name.removesuffix("_raw.csv")
    part = runner.Task(task.question_type, task.csv_path, str(folder / f"{stem}_{answers}_raw.csv"),
                       str(folder / f"{stem}_{answers}_metrics.csv"), task.prompt_types, pairs)
    folder.mkdir(parents=True, exist_ok=True)
    rows, _ = inspect(part, pairs)
    have = {(r["uid"], r["prompt_type"]) for r in rows}
    done = [r for r in inspect(task, full)[0]
            if (r["uid"], r["prompt_type"]) in pairs - have]
    if done:
        print(f"Copied {len(done)} finished answers from {Path(task.out_path).name}")
        runner._write(rows + done, part.out_path)
    return part, order


def merge_part(model, task, full, order, rows, root, task_name=None):
    """Add a finished range to the task's main output file, and score the task once complete.
    While a run of the whole task is going it keeps rewriting that file, so the range then stays
    in outputs/parts/ only: run the same --answers command again after that run to merge it."""
    name = Path(task.out_path).name
    with claim(f"{model}@{task_name}", shared=True) as free:
        if task_name and not free:
            print(f"A run of the whole task is still writing {name}, so this range is kept in {PARTS}/ "
                  "only. Run the same command again after that run has ended to merge it.")
            return
        _merge(model, task, full, order, rows, root, name)


def _merge(model, task, full, order, rows, root, name):
    with wait_for_lock(f"merge-{name}", f"[{model}] waiting to update {name}"):
        merged = {(r["uid"], r["prompt_type"]): r for r in [*inspect(task, full)[0], *rows]}
        merged = [merged[key] for key in order if key in merged]
        runner._write(merged, task.out_path)
        print(f"Merged {len(rows)} answers into {name}: {len(merged)}/{len(full)} done")
        if len(merged) == len(full):
            export(task, merged, root)
        else:
            print(f"{len(full) - len(merged)} answers are still missing. The scores are written when "
                  "the last range finishes, or run the task without --answers to do the rest.")


def evaluate(model, root=ROOT, only=None, answers=None):
    tasks = plan(model, root, tasks=only)
    expected, digests = check_inputs(tasks)
    # Another command may be running other tasks of this model and updating the same
    # <model>_run.json: update it one at a time.
    with wait_for_lock(f"run-json-{model}", f"[{model}] waiting to update {model}_run.json"):
        check_config(model, root, digests)
    finish = export
    if answers:
        if len(tasks) != 1:
            raise ValueError("--answers needs exactly one task")
        main_task, full = tasks[0], expected[tasks[0].out_path]
        part, order = start_part(main_task, full, answers, root)
        tasks, expected = [part], {part.out_path: part.pairs}

        def finish(_, rows, root):
            merge_part(model, main_task, full, order, rows, root, expand_tasks(only)[0])
    adapter = None
    for attempt in range(3):
        pending = []
        for task in tasks:
            target = expected[task.out_path]
            rows, failed = inspect(task, target)
            if len(rows) == len(target):
                finish(task, rows, root)
            else:
                pending.append(task)
                if failed and attempt < 2:
                    runner._write(rows, task.out_path)
        if not pending:
            print("Complete. All expected UID/prompt pairs are present.")
            return
        if attempt == 2:
            raise RuntimeError("Incomplete after retry. Inspect the log and rerun the same command.")
        if adapter is None:
            if runner.torch is None or not runner.torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable. Check allocation, NVIDIA driver and PyTorch build.")
            if runner.torch.cuda.device_count() != 1:
                raise RuntimeError("Expected a single visible GPU per worker")
            print("GPU:", runner.torch.cuda.get_device_name(0))
            adapter = get_adapter(model)
        print(f"Pass {attempt+1}: {len(pending)} pending tasks")
        runner.run_model_batch(model, adapter, pending, prompt_types=[], resume=True)
        tasks = pending


SMOKE_ITEMS = 1


def smoke(model, root=ROOT, items=SMOKE_ITEMS, only=None):
    """Pre-flight test of the real pipeline on the first item of every task.

    Same environment, same input validation (every item + every diagram),
    same adapter, GPU and prompts as the full run, but only `items` rows per task
    and every prompt (4 per text task, 12 for VisGeo).
    Writes ONLY to outputs/smoke/: the real outputs, the run fingerprint and
    the human-evaluation files are never touched.
    Fails (exit 1) on a load error, an inference error, a missing row or an
    empty answer. Truncation and unparseable answers are reported as warnings.
    """
    out = root / SMOKE
    tasks = plan(model, root, out=SMOKE + "/model_raw_output", metrics=SMOKE + "/results", tasks=only)
    check_inputs(tasks)
    if runner.torch is None or not runner.torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check allocation, NVIDIA driver and PyTorch build.")
    print("GPU:", runner.torch.cuda.get_device_name(0))
    adapter = get_adapter(model)
    summary = runner.run_model_batch(model, adapter, tasks, prompt_types=[],
                                     limit=items, resume=False)
    lines, failed = [f"SMOKE {model}  ({items} item(s) per task, every prompt)"], False
    if runner.torch.cuda.is_available():
        lines.append(f"peak GPU memory: {runner.torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    for (qtype, status, err) in summary or []:
        if status != "ok":
            failed = True
            lines.append(f"  TASK FAILED {qtype}: {err}")
    for task in tasks:
        path = Path(task.out_path)
        want = items * len(task.prompt_types)
        rows = runner.read_checkpoint(path) if path.exists() else []
        bad = [r for r in rows if not successful(r)]
        trunc = [r["prompt_type"] for r in rows if r.get("extraction_status") == "truncated"]
        unparsed = [r["prompt_type"] for r in rows
                    if r.get("extraction_status") not in ("ok", "ok_boxed", "truncated")
                    and successful(r)]
        ok = len(rows) == want and not bad
        failed |= not ok
        lines.append(f"  {'OK  ' if ok else 'FAIL'} {path.name:<45} rows {len(rows)}/{want}"
                     f"  errors/empty {len(bad)}  truncated {len(trunc)}  unparsed {len(unparsed)}")
        for r in bad[:3]:
            lines.append(f"       error [{r['prompt_type']}]: {(r.get('model_raw_output') or '')[:160]!r}")
        if trunc:
            lines.append(f"       warning: hit max_new_tokens in {trunc}")
        if unparsed:
            lines.append(f"       warning: answer not parsed in {unparsed}")
    lines.append("RESULT: " + ("FAILED" if failed else "PASSED"))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{model}_SMOKE.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if failed:
        raise RuntimeError("smoke test failed, see above")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Started by bash run.sh; see README.md.")
    cli.add_argument("model", choices=MODELS)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--tasks", nargs="+", choices=TASK_CHOICES)
    cli.add_argument("--answers", metavar="START-END")
    a = cli.parse_args()
    if a.smoke:
        smoke(a.model, only=a.tasks)
    else:
        evaluate(a.model, only=a.tasks, answers=a.answers)
