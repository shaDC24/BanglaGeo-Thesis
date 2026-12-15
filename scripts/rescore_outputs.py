"""
Re-score every stored raw output with the current scoring code (SCORING_VERSION
in common/extraction.py). No model, no GPU, no API calls. Gold answers / topics
are refreshed from the data CSVs.

  python scripts/rescore_outputs.py                       # data/ + outputs/model_raw_output/ + outputs/results/
  python scripts/rescore_outputs.py --models gpt_luna_6

Tasks: every task with a CSV in data/.
A (model, task) with no raw file, or an empty one, is skipped.
"""
import argparse
import os
import subprocess
import sys

CB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CB)
from common.dataset import find_task_files   # noqa: E402
from models.registry import MODEL_SPECS   # noqa: E402

data_dir, out_dir, met_dir = "data", "outputs/model_raw_output", "outputs/results"
TASKS = list(find_task_files(os.path.join(CB, data_dir))[0])

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=sorted(MODEL_SPECS))
a = ap.parse_args()
ok = skipped = failed = 0
for m in a.models:
    for t in TASKS:
        raw = os.path.join(CB, out_dir, f"{m}_{t}_raw.csv")
        if not os.path.isfile(raw) or os.path.getsize(raw) < 10:
            skipped += 1
            continue
        cmd = [sys.executable, "run_experiment.py", "--model", m, "--rescore",
               "--data_dir", data_dir, "--out_dir", out_dir, "--metrics_dir", met_dir]
        cmd += (["--question_types", "mcq", "--mcq_variants", t.split("_", 1)[1]]
                if t.startswith("mcq_") else ["--question_types", t])
        p = subprocess.run(cmd, cwd=CB, capture_output=True, text=True, encoding="utf-8",
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        line = next((l for l in p.stdout.splitlines() if "rescore:" in l), "").strip()
        if p.returncode == 0:
            ok += 1
            print(f"  ok    {m}/{t}   {line}")
        else:
            failed += 1
            print(f"  FAIL  {m}/{t}\n" + "\n".join("        " + l for l in (p.stdout + p.stderr).splitlines()[-5:]))
print(f"\nrescored={ok}  skipped={skipped}  failed={failed}")
sys.exit(1 if failed else 0)
