"""Linux coordinator. Only the per-model subprocess needs third-party packages."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.dataset import TASK_CHOICES, TASK_ORDER, count_rows, expand_tasks, find_task_files, task_type
from common.prompts import PROMPT_TYPES_BY_QUESTION_TYPE
from models.registry import MODEL_SPECS
from scripts import env_tools

# Every local (GPU) model this launcher can run; the API models run with scripts/run_api_full.py.
MODELS = tuple(m for m in MODEL_SPECS if not m.startswith(("gpt", "gemini"))
               and (ROOT / "models" / f"{m}.py").exists())
EXPERIMENTS = "configs/experiments.txt"
# Input and output folders, relative to CODE_BASE. Task CSVs are found by name (common/dataset.py).
DATA = "data"
RAW = "outputs/model_raw_output"
RESULTS = "outputs/results"
HUMAN = "outputs/human_evaluation"
SMOKE = "outputs/smoke"
STATE = ROOT / "logs" / "launcher"
HALT = threading.Event()
TOOLCHAIN = {"uv": None, "python": None}     # filled once by preflight() in main()
csv.field_size_limit(16 * 1024 * 1024)


# A GPU counts as free when nothing else runs on it and it uses at most this much memory.
# On a shared server this keeps a model off a GPU that someone else is using (GPU 0 included):
# loading a 4-bit model onto a nearly full GPU fails with "Some modules are dispatched on the
# CPU or the disk". Change it in .env: BANGLAGEO_GPU_MAX_USED_GB=4
GPU_MAX_USED_GB_DEFAULT = 2.0


def gpu_table():
    """Every GPU nvidia-smi sees: index, uuid, total/used memory (GB) and the number of
    compute processes on it. [] when nvidia-smi is missing or fails."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used",
             "--format=csv,noheader,nounits"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return []
    procs = {}
    try:
        apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
        for line in apps.splitlines():
            if "," in line:
                uuid = line.split(",")[0].strip()
                procs[uuid] = procs.get(uuid, 0) + 1
    except (OSError, subprocess.CalledProcessError):
        pass

    def gb(value):
        try:
            return float(value) / 1024
        except ValueError:               # "[N/A]" (e.g. MIG): unknown
            return None

    rows = []
    for line in out.splitlines():
        part = [x.strip() for x in line.split(",")]
        if len(part) >= 4 and part[1]:
            rows.append({"index": part[0], "uuid": part[1], "total": gb(part[2]),
                         "used": gb(part[3]), "procs": procs.get(part[1], 0)})
    return rows


def free_gpus(rows, max_used_gb):
    """UUIDs of the free GPUs, the most free memory first, and a printable table."""
    free, lines = [], ["GPUs on this machine:"]
    for r in rows:
        busy = r["procs"] > 0 or (r["used"] is not None and r["used"] > max_used_gb)
        mem = ("memory unknown" if r["used"] is None or r["total"] is None
               else f"{r['used']:5.1f} / {r['total']:5.1f} GB used")
        lines.append(f"  GPU {r['index']:>2}  {mem}  {r['procs']} process(es)  "
                     f"{'busy -> skipped' if busy else 'free'}")
        if not busy:
            free.append(r)
    # most free memory first; GPUs whose memory nvidia-smi cannot report go last
    free.sort(key=lambda r: -(r["total"] - r["used"]) if None not in (r["total"], r["used"]) else 1)
    return [r["uuid"] for r in free], "\n".join(lines)


def device_list():
    """GPUs to use. An explicit allocation (CUDA_VISIBLE_DEVICES, SLURM) is used as given.
    Otherwise every GPU is checked with nvidia-smi and only free ones are used, so a model is
    never placed on a busy GPU just because it is GPU 0. Keep UUIDs and MIG IDs intact."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        if os.environ.get("SLURM_JOB_ID") and os.environ.get("SLURM_STEP_GPUS"):
            visible = os.environ["SLURM_STEP_GPUS"]
        elif os.environ.get("SLURM_JOB_ID") and os.environ.get("SLURM_JOB_GPUS"):
            visible = os.environ["SLURM_JOB_GPUS"]
    if visible is None:
        rows = gpu_table()
        if not rows:
            raise RuntimeError("nvidia-smi did not list any GPU. Check the NVIDIA driver.")
        try:
            limit = float(os.environ.get("BANGLAGEO_GPU_MAX_USED_GB", GPU_MAX_USED_GB_DEFAULT))
        except ValueError:
            limit = GPU_MAX_USED_GB_DEFAULT
        devices, table = free_gpus(rows, limit)
        print(table, flush=True)
        if not devices:
            raise RuntimeError(
                f"every GPU is busy (more than {limit:g} GB used or another process running). "
                "Wait until one is free, or choose GPUs yourself, e.g. CUDA_VISIBLE_DEVICES=2 bash run.sh ...")
        return devices
    devices = []
    for value in visible.split(","):
        value = value.strip()
        if value in ("", "-1"):
            break
        if value not in devices:
            devices.append(value)
    return devices


@contextmanager
def claim(name):
    """Kernel locks are released after crashes. Never reuse PID files to kill jobs."""
    import fcntl
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / (name + ".lock")).open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def state_file(model):
    return STATE / (model + ".state")


def set_state(model, value):
    path = state_file(model)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(value + "\n")
    tmp.replace(path)
    print(f"[{model}] {value}", flush=True)


def stop_file(model):
    return STATE / (model + ".stop")


def cancelled(model):
    return HALT.is_set() or stop_file(model).exists()


def read_experiments(path=None):
    """configs/experiments.txt -> {model: [task, ...]} for every line not commented out.
    A line is 'model task [task ...]'; a model name alone means every task."""
    path = Path(path or ROOT / EXPERIMENTS)
    plan = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        model, tasks = words[0], words[1:]
        where = f"{path.name} line {number}"
        if model not in MODELS:
            raise ValueError(f"{where}: unknown model {model!r}. Local models: {' '.join(MODELS)}")
        if model in plan:
            raise ValueError(f"{where}: {model} is listed twice")
        try:
            plan[model] = expand_tasks(tasks) if tasks else list(TASK_ORDER)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from None
    if not plan:
        raise ValueError(f"{path.name} lists no model (every line is commented out)")
    return plan


def tasks_for(models, override=None):
    """{model: tasks}: --tasks if given, else the model's line in experiments.txt,
    else (a model that is commented out there) every task."""
    if override:
        return {m: expand_tasks(override) for m in models}
    plan = read_experiments()
    return {m: plan.get(m, list(TASK_ORDER)) for m in models}


def control(models, stop=False):
    plan = {} if stop else tasks_for(models)
    sizes = {} if stop else data_sizes()
    for model in models:
        with claim(model) as free:
            if stop:
                if not free:
                    stop_file(model).touch()
                print(model, "idle" if free else "stop requested")
                continue
            state = state_file(model)
            label = state.read_text().strip() if state.exists() else "idle"
            if free and label.startswith(("running", "queued", "setup")):
                label = "interrupted"
            saved = target = errors = bn = bn_target = 0
            for task in plan[model]:
                if task not in sizes:
                    continue
                n = sizes[task]
                prompts = PROMPT_TYPES_BY_QUESTION_TYPE[task_type(task)]
                target += n * len(prompts)
                bn_target += n * sum(p.endswith("bangla_reasoning") for p in prompts)
                path = ROOT / RAW / f"{model}_{task}_raw.csv"
                if not path.exists():
                    continue
                seen = set()
                with path.open(encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        key = (row["uid"], row["prompt_type"])
                        if key in seen or key[1] not in prompts or not successful(row):
                            errors += 1
                            continue
                        seen.add(key)
                        bn += key[1].endswith("bangla_reasoning")
                saved += len(seen)
            print(f"{model:28s} {saved:6d}/{target}   BN {bn:5d}/{bn_target}   errors {errors:4d}   {label}")


def data_sizes():
    """Rows per task for every task with a CSV in data/."""
    present, _ = find_task_files(str(ROOT / DATA))
    return {task: count_rows(path) for task, path in present.items()}


def report_data(plan):
    """Print the task files found in data/ and what each chosen model will run.
    plan = {model: tasks}. Returns a list of problems (empty when ready)."""
    try:
        present, missing = find_task_files(str(ROOT / DATA))
    except (OSError, ValueError) as exc:
        return [f"data: {exc}"]
    sizes = {task: count_rows(path) for task, path in present.items()}
    prompts = {t: len(PROMPT_TYPES_BY_QUESTION_TYPE[task_type(t)]) for t in TASK_ORDER}
    print(f"\nData files in {DATA}/:")
    for task, path in present.items():
        print(f"  {task:<16} {Path(path).name:<32} {sizes[task]:6d} items x {prompts[task]:2d} prompts")
    for task in missing:
        print(f"  {task:<16} {'(no file)':<32}")
    problems = []
    print("\nWhat each model runs:")
    for model, tasks in plan.items():
        run = [t for t in tasks if t in sizes]
        skip = [t for t in tasks if t not in sizes]
        answers = sum(sizes[t] * prompts[t] for t in run)
        print(f"  {model:<28} {' '.join(run) or '-':<52} {answers:7d} answers"
              + (f"   (no data: {' '.join(skip)})" if skip else ""))
        if not run:
            problems.append(f"{model}: none of its tasks ({' '.join(tasks)}) has a file in {DATA}/")
    return problems


def successful(row):
    raw = (row.get("model_raw_output") or "").strip()
    return bool(raw) and not raw.startswith(("[ERROR]", "[OOM_ERROR]")) and (
        row.get("extraction_status") != "inference_error")


class Stopped(Exception):
    pass


def command(args, model, env, log):
    if cancelled(model):
        raise Stopped
    with subprocess.Popen(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                          start_new_session=True) as proc:
        while proc.poll() is None:
            if cancelled(model):
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise Stopped
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        return proc.returncode


def environment(model, run, log=None):
    """Create or repair all_venv/venv_<model> with Python 3.12 and the PyTorch build
    that works on this GPU (scripts/env_tools.py). A valid stamp skips reinstalling."""
    build = env_tools.install_env(model, TOOLCHAIN["uv"], TOOLCHAIN["python"], run, log, ROOT)
    msg = f"[{model}] environment ready: Python {env_tools.PYTHON_VERSION}, torch {env_tools.TORCH} build '{build}'"
    print(msg, file=log, flush=True)
    return str(ROOT / "all_venv" / ("venv_" + model) / "bin" / "python")


def launch(model, device, smoke=False, tasks=None):
    logpath = ROOT / "logs" / (f"smoke_{model}.log" if smoke else f"run_{model}.log")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, PYTHONUNBUFFERED="1",
               TORCHDYNAMO_DISABLE="1", TORCH_COMPILE_DISABLE="1",
               TOKENIZERS_PARALLELISM="false", PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    with logpath.open("a", encoding="utf-8") as log:
        print(f"\n=== {time.ctime()} {model} on {device} ===", file=log, flush=True)
        set_state(model, f"setup on {device} | {logpath.relative_to(ROOT)}")
        py = environment(model, lambda args: command(args, model, env, log), log)
        set_state(model, f"{'smoke test' if smoke else 'running'} on {device} | {logpath.relative_to(ROOT)}")
        chosen = ["--tasks", *tasks] if tasks else []
        if smoke:
            if command([py, "-u", "scripts/evaluate.py", "--smoke", model, *chosen], model, env, log):
                raise RuntimeError(f"smoke test failed, see {SMOKE}/{model}_SMOKE.txt")
        elif command([py, "-u", "scripts/evaluate.py", model, *chosen], model, env, log):
            raise RuntimeError("evaluation incomplete")


def schedule(models, devices, smoke=False, tasks=None):
    """Reserve queued models too, so a second invocation cannot start them.
    tasks = {model: [task, ...]} (default: every task with data)."""
    tasks = tasks or {}
    work = queue.Queue()
    results = {}
    with ExitStack() as stack:
        for model in models:
            if not stack.enter_context(claim(model)):
                results[model] = "already active"
                continue
            stop_file(model).unlink(missing_ok=True)
            set_state(model, "queued")
            work.put(model)
        slots = []
        for device in devices:
            if len(slots) >= work.qsize():
                break
            lock = hashlib.sha256(f"{socket.gethostname()}:{device}".encode()).hexdigest()
            if stack.enter_context(claim("gpu-" + lock)):
                slots.append(device)
        if not slots and not work.empty():
            while not work.empty():
                set_state(work.get(), "no free GPU")
            raise RuntimeError("No free allocated GPU. Check CUDA_VISIBLE_DEVICES and active jobs.")

        def consume(device):
            while True:
                try:
                    model = work.get_nowait()
                except queue.Empty:
                    return
                try:
                    if cancelled(model):
                        raise Stopped
                    launch(model, device, smoke=smoke, tasks=tasks.get(model))
                    result = "smoke test passed" if smoke else "completed"
                except Stopped:
                    result = "stopped"
                except Exception as exc:
                    result = f"failed ({exc}) | see logs/run_{model}.log"
                results[model] = result
                set_state(model, result)

        with ThreadPoolExecutor(max_workers=max(1, len(slots))) as pool:
            workers = [pool.submit(consume, device) for device in slots]
            for worker in workers:
                worker.result()
    print("\nSummary")
    for model in models:
        print(f"  {model:28s} {results[model]}")
    return int(any(v not in ("completed", "smoke test passed") for v in results.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="BanglaGeo local GPU evaluation",
        epilog=f"Models for 'all' and their tasks: {EXPERIMENTS}. "
               "--tasks overrides the tasks for this run.")
    parser.add_argument("action", choices=(*MODELS, "all", "status", "stop", "smoke", "check"))
    parser.add_argument("target", nargs="?", choices=(*MODELS, "all"))
    parser.add_argument("--tasks", nargs="+", choices=TASK_CHOICES, metavar="TASK",
                        help=f"run only these tasks: {' '.join(TASK_CHOICES)}")
    parser.add_argument("--parse-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.action == "smoke" and not args.target:
        parser.error("specify a model name or all: bash run.sh smoke MODEL|all")
    if args.action == "stop" and not args.target:
        parser.error("specify a model name or all to stop")
    if args.action not in ("smoke", "check", "status", "stop") and args.target:
        parser.error("only smoke, check, status and stop accept a second argument")
    if args.tasks and args.action in ("status", "stop"):
        parser.error("--tasks applies to all, MODEL, smoke and check")
    try:
        everyone = list(read_experiments())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.parse_only:            # used by run.sh to catch mistakes before detaching
        return 0

    target = args.target if args.action in ("smoke", "check", "status", "stop") else args.action
    chosen = everyone if target in (None, "all") else [target]
    if args.action in ("status", "stop"):
        control(chosen, args.action == "stop")
        return 0
    plan = tasks_for(chosen, args.tasks)
    env_tools.load_dotenv(ROOT / ".env")
    if args.action == "check":
        _, _, problems = env_tools.preflight(chosen, fix=False)
        problems = [*problems, *report_data(plan)]
        print("\nRESULT:", "ready" if not problems else f"{len(problems)} problem(s) to fix first")
        return 1 if problems else 0
    uv, python, problems = env_tools.preflight(chosen, fix=True)
    problems = [*problems, *report_data(plan)]
    if problems:
        print("\nNothing was started. Fix these first (details above):")
        for p in problems:
            print("  -", p)
        return 2
    TOOLCHAIN.update(uv=uv, python=python)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: HALT.set())
    return schedule(chosen, device_list(), smoke=args.action == "smoke", tasks=plan)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError, env_tools.SetupError) as exc:
        sys.exit(f"Launcher error: {exc}")
