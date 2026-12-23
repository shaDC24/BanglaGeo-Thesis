"""
Run the OpenRouter API models (gpt_luna_6, gemini38_flash) on every task in data/
(each task's CSV, found by name, all rows). Windows / Mac / Linux, no GPU.
Run from CODE_BASE. Same file names as the local models:
  data/ -> outputs/model_raw_output/  outputs/results/

Tasks (one job = one model x one task = one process; jobs run in parallel):
  entailment, mcq_original, mcq_random, word_problem : zero_shot cot bangla bangla_reasoning
  visual_problem : 9 conditions (diagram/perception/diagram_perception x zs/cot/bangla)
                   + 3 *_bangla_reasoning = 12 (change the 9 with --vis_prompts)
  Same prompts as the local GPU runs. --no_bangla_reasoning drops the explicit
  Bangla-explanation prompts (3 per text file, 9 for VisGeo).

Every job uses --resume and first removes [ERROR] rows, so re-running the same
command continues where it stopped (power cut, Ctrl+C, key credit limit).

  python scripts/run_api_full.py                                    # both models
  python scripts/run_api_full.py --models gemini38_flash
  python scripts/run_api_full.py --tasks word_problem visual_problem
  python scripts/run_api_full.py --status                           # progress + cost, no calls
  python scripts/run_api_full.py --dry_run                          # data/prompt/image check, no calls
  python scripts/run_api_full.py --test                             # 3 items per task -> outputs/api_test/

The key is read from OPENROUTER_API_KEY or from CODE_BASE/.env.
Logs: logs/api_<tag>_<model>_<task>.log ; cost per call: logs/api_usage_<model>_<tag>_<task>.csv
The key's credit limit on openrouter.ai is the hard spending stop.
"""
import argparse
import csv
import glob
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

CB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CB)
from common.dataset import TASK_ORDER, find_task_files  # noqa: E402
from common.prompts import VISUAL_BANGLA_REASONING  # noqa: E402

MODELS = ["gpt_luna_6", "gemini38_flash"]
TASKS = list(TASK_ORDER)
TEXT_PROMPTS = ["zero_shot", "cot", "bangla"]
VIS9 = ["diagram_zs", "perception_zs", "diagram_perception_zs",
        "diagram", "perception", "diagram_perception",
        "diagram_bangla", "perception_bangla", "diagram_perception_bangla"]
DATA, RAW, RESULTS, TAG = "data", "outputs/model_raw_output", "outputs/results", "data"
ERR = ("[ERROR]", "[OOM_ERROR]")


def load_key():
    """OPENROUTER_API_KEY from the environment or CODE_BASE/.env (same rule as the adapter)."""
    sys.path.insert(0, CB)
    from models.openrouter_base import _openrouter_key
    key = _openrouter_key()
    return bool(key) and key != "your_openrouter_key_here"


def task_csv(data_dir, task):
    present, _ = find_task_files(os.path.join(CB, data_dir))
    return present[task]


def prompts_for(task, vis, bangla_reasoning=False):
    visual = task == "visual_problem"
    base = vis if visual else TEXT_PROMPTS
    if not bangla_reasoning:
        return base
    extra = VISUAL_BANGLA_REASONING if visual else ("bangla_reasoning",)
    return list(dict.fromkeys([*base, *extra]))


def raw_path(out_dir, model, task):
    return os.path.join(CB, out_dir, f"{model}_{task}_raw.csv")


def read_raw(path):
    if not os.path.isfile(path) or os.path.getsize(path) < 10:
        return None
    return pd.read_csv(path, keep_default_na=False, dtype=str)


def drop_error_rows(path):
    df = read_raw(path)
    if df is None or "model_raw_output" not in df.columns:
        return 0
    bad = df["model_raw_output"].str.startswith(ERR)
    if bad.any():
        df[~bad].to_csv(path, index=False, encoding="utf-8")
    return int(bad.sum())


def usage(model, sample, task):
    p = os.path.join(CB, "logs", f"api_usage_{model}_{sample}_{task}.csv")
    cost = calls = 0
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                calls += 1
                try:
                    cost += float(r.get("cost_usd") or 0)
                except ValueError:
                    pass
    return cost, calls


def status(a, data_dir, out_dir, vis, tag):
    print(f"\n{'model':<16}{'task':<16}{'done':>7}{'/total':>8}{'errors':>8}{'calls':>7}{'cost $':>9}{'acc':>8}")
    grand = 0.0
    for m in a.models:
        for t in a.tasks:
            n = len(pd.read_csv(task_csv(data_dir, t), keep_default_na=False))
            if a.limit:
                n = min(n, a.limit)
            total = n * len(prompts_for(t, vis, a.bangla_reasoning))
            df = read_raw(raw_path(out_dir, m, t))
            done = err = 0
            acc = ""
            if df is not None:
                if "prompt_type" in df.columns:
                    df = df[df["prompt_type"].isin(prompts_for(t, vis, a.bangla_reasoning))]
                done = len(df)
                err = int(df["model_raw_output"].str.startswith(ERR).sum())
                if done:
                    acc = f"{(df['correct'].str.lower() == 'true').mean():.3f}"
            cost, calls = usage(m, tag, t)
            grand += cost
            print(f"{m:<16}{t:<16}{done:>7}{'/' + str(total):>8}{err:>8}{calls:>7}{cost:>9.3f}{acc:>8}")
    print(f"\nlogged API cost ({tag}): ${grand:.3f}")
    return grand


def run_job(m, t, a, data_dir, out_dir, met_dir, vis, mode, tag):
    log = os.path.join(CB, "logs", f"api_{tag}_{m}_{t}.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    if mode == "run":
        n = drop_error_rows(raw_path(out_dir, m, t))
        if n:
            print(f"  [{m}/{t}] {n} earlier [ERROR] row(s) removed; they run again", flush=True)
    cmd = [sys.executable, "run_experiment.py", "--model", m,
           "--data_dir", data_dir, "--out_dir", out_dir, "--metrics_dir", met_dir,
           "--prompts", *prompts_for(t, vis, a.bangla_reasoning)]
    cmd += (["--question_types", "mcq", "--mcq_variants", t.split("_", 1)[1]]
            if t.startswith("mcq_") else ["--question_types", t])
    cmd += {"run": ["--resume"], "dry": ["--dry_run"], "rescore": ["--rescore"]}[mode]
    if a.limit and mode != "rescore":
        cmd += ["--limit", str(a.limit)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8",
               OPENROUTER_USAGE_LOG=os.path.join(CB, "logs", f"api_usage_{m}_{tag}_{t}.csv"))
    t0 = time.time()
    print(f"  START {m}/{t}   (log: logs/{os.path.basename(log)})", flush=True)
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {mode}: {' '.join(cmd[1:])}\n")
        fh.flush()
        rc = subprocess.call(cmd, cwd=CB, stdout=fh, stderr=subprocess.STDOUT, env=env)
    print(f"  {'DONE ' if rc == 0 else 'FAILED'} {m}/{t}  exit={rc}  {(time.time() - t0) / 60:.1f} min", flush=True)
    return m, t, rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--tasks", nargs="+", default=None, choices=TASKS)
    ap.add_argument("--no_bangla_reasoning", dest="bangla_reasoning", action="store_false",
                    help="leave out the explicit Bangla-reasoning prompts (on by default, "
                         "for text and all three visual inputs)")
    ap.add_argument("--bangla_reasoning", dest="bangla_reasoning", action="store_true",
                    help=argparse.SUPPRESS)   # the default; kept so older commands still work
    ap.set_defaults(bangla_reasoning=True)
    ap.add_argument("--vis_prompts", nargs="+", default=None,
                    help="VisGeo prompt types (default: the 9 conditions)")
    ap.add_argument("--parallel", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="first N items per task")
    ap.add_argument("--test", action="store_true",
                    help="small test: first 3 items per task into outputs/api_test/")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--status", action="store_true")
    g.add_argument("--dry_run", action="store_true")
    g.add_argument("--rescore", action="store_true")
    a = ap.parse_args()

    data_dir, out_dir, met_dir, tag = DATA, RAW, RESULTS, TAG
    present, missing = find_task_files(os.path.join(CB, data_dir))
    for t in missing:
        print(f"skipping {t}: no {t}*.csv file in {data_dir}/")
    if a.test:
        out_dir, met_dir, tag = "outputs/api_test/model_raw_output", "outputs/api_test/results", "test"
        a.limit = a.limit or 3
    absent = [t for t in a.tasks or [] if t not in present]
    if absent:
        sys.exit(f"no data file for {absent} in {data_dir}/ (a CSV whose name starts with the task name)")
    a.tasks = a.tasks or list(present)
    if not a.tasks:
        sys.exit(f"no task CSV found in {data_dir}/")
    vis = a.vis_prompts or VIS9

    if a.status:
        status(a, data_dir, out_dir, vis, tag)
        return
    mode = "dry" if a.dry_run else "rescore" if a.rescore else "run"
    if mode == "run" and not load_key():
        sys.exit("OPENROUTER_API_KEY not found (environment or CODE_BASE/.env).")

    jobs = [(m, t) for m in a.models for t in a.tasks]
    print(f"data={data_dir}  mode={mode}  out={out_dir}  jobs={len(jobs)}  parallel={a.parallel}"
          + (f"  limit={a.limit}" if a.limit else ""))
    with ThreadPoolExecutor(max_workers=max(1, a.parallel)) as ex:
        res = list(ex.map(lambda j: run_job(j[0], j[1], a, data_dir, out_dir, met_dir, vis, mode, tag), jobs))
    if mode == "dry":
        print("dry run: see logs/api_*.log ('DRY RUN OK' per job)")
    status(a, data_dir, out_dir, vis, tag)

    if a.test and mode == "run":
        for m in a.models:
            cost = sum(usage(m, tag, t)[0] for t in a.tasks)
            calls = sum(usage(m, tag, t)[1] for t in a.tasks)
            if calls:
                per = cost / calls
                n = sum(len(pd.read_csv(present[t], keep_default_na=False))
                        * len(prompts_for(t, vis, a.bangla_reasoning)) for t in a.tasks)
                print(f"[{m}] ${per:.5f}/call -> full run of {', '.join(a.tasks)}: "
                      f"{n} calls ≈ ${per * n:.2f}")
    failed = [f"{m}/{t}" for m, t, rc in res if rc != 0]
    if failed:
        print("FAILED:", ", ".join(failed), "-> read their logs, fix, re-run the same command")
        sys.exit(1)
    print("all jobs finished")


if __name__ == "__main__":
    main()
