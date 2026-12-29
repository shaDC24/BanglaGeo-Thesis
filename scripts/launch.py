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
from common.dataset import (TASK_CHOICES, TASK_ORDER, count_rows, expand_tasks, find_task_files,
                            parse_answers, task_type)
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
PARTS = "outputs/parts"        # unfinished and finished --answers ranges
HUMAN = "outputs/human_evaluation"
SMOKE = "outputs/smoke"
STATE = ROOT / "logs" / "launcher"
HALT = threading.Event()
TOOLCHAIN = {"uv": None, "python": None}     # filled once by preflight() in main()
csv.field_size_limit(16 * 1024 * 1024)


# A GPU is usable when it has enough FREE MEMORY for the model. Other people's jobs on the same
# GPU do not matter by themselves: what matters is whether the 4-bit model fits in what is left.
# (Before, any GPU with another process, or more than 2 GB used, was skipped, even with 50 GB free.)
#
# Rough VRAM a model needs in 4-bit, in GB, INCLUDING headroom for activations, the KV cache and
# the diagram images. These are estimates: check them against the "GPU memory used" line of
# `bash run.sh smoke MODEL` and edit the numbers if needed.
MODEL_VRAM_GB = {
    "qwen25vl_32b": 24, "gemma3_12b": 12, "glm4_1v_9b": 10, "internvl3_8b": 10,
    "llama32_vision_11b": 12, "minicpmv4_5": 10, "phi4_reasoning_vision_15b": 14,
    "pixtral_12b": 14, "llava_2_8b": 10, "kimi_vl_a3b_instruct": 14,
    "kimi_vl_a3b_thinking": 14, "paligemma2_10b": 12,
}
VRAM_DEFAULT_GB = 16          # for a model that is not in the table
GPU_SAFETY_GB = 1.0           # kept free on top of the estimate
MODELS_PER_GPU_DEFAULT = 4    # upper bound on models that share one GPU


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def model_need_gb(model):
    """GB of free GPU memory the model needs. BANGLAGEO_GPU_MIN_FREE_GB overrides the table
    for every model (0 turns the memory check off)."""
    override = os.environ.get("BANGLAGEO_GPU_MIN_FREE_GB")
    if override not in (None, ""):
        return _env_float("BANGLAGEO_GPU_MIN_FREE_GB", VRAM_DEFAULT_GB)
    return float(MODEL_VRAM_GB.get(model, VRAM_DEFAULT_GB))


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


def gpu_free_gb(device, rows=None):
    """Free memory (GB) of one GPU right now, matched by index or UUID. None if unknown."""
    rows = gpu_table() if rows is None else rows
    for r in rows:
        if device in (r["index"], r["uuid"]):
            if r["total"] is None or r["used"] is None:
                return None
            return r["total"] - r["used"]
    return None


def free_gpus(rows, min_free_gb):
    """UUIDs of the GPUs with at least min_free_gb free, the most free memory first, and a
    printable table. Processes of other users do not exclude a GPU: only free memory counts."""
    usable, lines = [], [f"GPUs on this machine (a model needs about {min_free_gb:g} GB free):"]
    for r in rows:
        known = r["used"] is not None and r["total"] is not None
        free = r["total"] - r["used"] if known else None
        ok = free is None or free >= min_free_gb          # unknown memory (MIG): allowed, last
        mem = (f"memory unknown" if free is None
               else f"{free:5.1f} GB free of {r['total']:5.1f}")
        lines.append(f"  GPU {r['index']:>2}  {mem}  {r['procs']} process(es)  "
                     f"{'usable' if ok else 'too little free memory -> skipped'}")
        if ok:
            usable.append(r)
    usable.sort(key=lambda r: -(r["total"] - r["used"]) if None not in (r["total"], r["used"]) else 1)
    return [r["uuid"] for r in usable], "\n".join(lines)


def device_list(need_gb=None):
    """GPUs to use. An explicit allocation (CUDA_VISIBLE_DEVICES, SLURM) is used as given.
    Otherwise every GPU is checked with nvidia-smi and the ones with enough FREE MEMORY for the
    smallest model of this run are used, most free memory first. Keep UUIDs and MIG IDs intact."""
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
        limit = (need_gb if need_gb is not None else _env_float("BANGLAGEO_GPU_MIN_FREE_GB", 8.0)) + GPU_SAFETY_GB
        if os.environ.get("BANGLAGEO_GPU_MIN_FREE_GB") not in (None, ""):
            limit = _env_float("BANGLAGEO_GPU_MIN_FREE_GB", limit)
        devices, table = free_gpus(rows, limit)
        print(table, flush=True)
        if not devices:
            raise RuntimeError(
                f"no GPU has {limit:g} GB of free memory. Wait until memory is free, lower "
                "BANGLAGEO_GPU_MIN_FREE_GB in .env, or choose GPUs yourself, "
                "e.g. CUDA_VISIBLE_DEVICES=2 bash run.sh ...")
        return devices
    devices = []
    for value in visible.split(","):
        value = value.strip()
        if value in ("", "-1"):
            break
        if value not in devices:
            devices.append(value)
    return devices


def ensure_gpu_memory(model, device, log=None):
    """Right before the model loads (environment setup and weight download can take a long
    time, and someone may have taken the GPU meanwhile): wait for enough free memory, so the
    load does not fail with 'Some modules are dispatched on the CPU or the disk'."""
    need = model_need_gb(model)
    if need <= 0:
        return
    wait_s = _env_float("BANGLAGEO_GPU_WAIT_MIN", 30.0) * 60
    deadline, last = time.time() + wait_s, 0.0
    while True:
        free = gpu_free_gb(device)
        if free is None or free - GPU_SAFETY_GB >= need:
            return
        msg = (f"[{model}] GPU {device} has {free:.1f} GB free, needs about {need:g} GB; "
               "waiting for memory to be released")
        if time.time() - last > 300:
            print(msg, flush=True)
            print(msg, file=log, flush=True)
            last = time.time()
        if cancelled(model):
            raise Stopped
        if time.time() > deadline:
            raise RuntimeError(
                f"GPU {device} still has only {free:.1f} GB free after waiting; {model} needs about "
                f"{need:g} GB. Run the same command again later: finished answers are kept.")
        time.sleep(30)


@contextmanager
def claim(name, shared=False):
    """Kernel locks are released after crashes. Never reuse PID files to kill jobs.
    Several holders can have a shared lock at once, but not next to a normal one."""
    import fcntl
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / (name + ".lock")).open("a+") as f:
        try:
            fcntl.flock(f, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


@contextmanager
def wait_for_lock(name, message, log=None):
    """Like claim(), but waits until the lock is free (printing `message` once)."""
    import fcntl
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / (name + ".lock")).open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(message, flush=True)
            print(message, file=log, flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


# GPUs are shared between commands too. Every run notes on its GPU how much memory it needs (a
# .res file in STATE); a new run goes on a GPU only if its need fits in the free memory minus every
# live note. A note counts only while its file is locked, so a crashed run's note is ignored.
# Notes are counted on top of the memory already in use, which keeps a safe margin while models load.
def gpu_key(device, rows=None):
    """Same name for a GPU whether it is given by index or by UUID."""
    for r in (gpu_table() if rows is None else rows):
        if device in (r["index"], r["uuid"]):
            device = r["uuid"]
    return "gpu-" + hashlib.sha256(f"{socket.gethostname()}:{device}".encode()).hexdigest()


@contextmanager
def gpu_pick(key):
    """One command at a time decides what fits on a GPU and notes it."""
    import fcntl
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / (key + ".pick")).open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def gpu_notes(key):
    """GB noted by the runs on this GPU right now, from every command."""
    import fcntl
    notes = []
    for path in STATE.glob(key + "+*.res"):
        try:
            with path.open() as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:              # its run is alive
                    notes.append(float(f.read() or 0))
                else:                                # left by a run that crashed
                    path.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass
    return notes


def note_gpu(key, name, gb):
    """Note that run `name` uses about `gb` GB of this GPU; call with gpu_pick held."""
    import fcntl
    STATE.mkdir(parents=True, exist_ok=True)
    path = STATE / f"{key}+{name}.res"
    f = path.open("w")
    fcntl.flock(f, fcntl.LOCK_EX)
    f.write(str(gb))
    f.flush()
    return path, f


def drop_note(note):
    path, f = note
    path.unlink(missing_ok=True)
    f.close()


# With --tasks, a run is named after its model AND tasks (e.g. kimi_vl_a3b_instruct+entailment),
# so the same model can run different tasks at the same time from separate commands: each gets
# its own state, stop file and log, and takes its own free GPU (every GPU has a lock, see
# schedule()). Each (model, task) pair is locked too, so one task never runs twice at once.
# --answers START-END adds the range to the name (kimi_vl_a3b_instruct+mcq_random+1000-2500).
# Ranges share the (model, task) lock: they run together, and also next to a run of the whole task.
JOB_SUFFIX = ""                  # set by main() from --tasks and --answers
JOB_ANSWERS = None               # set by main() from --answers


def run_name(model):
    return model + JOB_SUFFIX


def jobs_of(model):
    """The runs of a model that logs/launcher/ knows: the plain one and any model+task one."""
    extra = sorted(p.stem for p in STATE.glob(f"{model}+*.state"))
    return ([model] if state_file(model).exists() or not extra else []) + extra


def state_file(name):
    return STATE / (name + ".state")


def set_state(model, value):
    path = state_file(run_name(model))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(value + "\n")
    tmp.replace(path)
    print(f"[{run_name(model)}] {value}", flush=True)


def stop_file(name):
    return STATE / (name + ".stop")


def cancelled(model):
    return HALT.is_set() or stop_file(run_name(model)).exists()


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
    for model, name in ((m, n) for m in models for n in jobs_of(m)):
        with claim(name) as free:
            if stop:
                if not free:
                    stop_file(name).touch()
                print(name, "idle" if free else "stop requested")
                continue
            state = state_file(name)
            label = state.read_text().strip() if state.exists() else "idle"
            if free and label.startswith(("running", "queued", "setup")):
                label = "interrupted"
            saved = target = errors = bn = bn_target = 0
            words = name.split("+")[1:]
            answers = words.pop() if words and words[-1][0].isdecimal() else None
            for task in (expand_tasks(words) if words else plan[model]):
                if task not in sizes:
                    continue
                n = sizes[task]
                prompts = PROMPT_TYPES_BY_QUESTION_TYPE[task_type(task)]
                first, last = parse_answers(answers) if answers else (1, n * len(prompts))
                target += last - first + 1
                bn_target += sum(prompts[i % len(prompts)].endswith("bangla_reasoning")
                                 for i in range(first - 1, last))
                path = (ROOT / PARTS / f"{model}_{task}_{answers}_raw.csv" if answers
                        else ROOT / RAW / f"{model}_{task}_raw.csv")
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
            print(f"{name:34s} {saved:6d}/{target}   BN {bn:5d}/{bn_target}   errors {errors:4d}   {label}")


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
    logpath = ROOT / "logs" / (f"smoke_{run_name(model)}.log" if smoke else f"run_{run_name(model)}.log")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, PYTHONUNBUFFERED="1",
               TORCHDYNAMO_DISABLE="1", TORCH_COMPILE_DISABLE="1",
               TOKENIZERS_PARALLELISM="false", PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    with logpath.open("a", encoding="utf-8") as log:
        print(f"\n=== {time.ctime()} {model} on {device} ===", file=log, flush=True)
        set_state(model, f"setup on {device} | {logpath.relative_to(ROOT)}")
        # Two commands for the same model (different tasks) share all_venv/venv_<model>:
        # only one installs it at a time, the other then finds it ready.
        with wait_for_lock("env-" + model, f"[{run_name(model)}] waiting for another command to finish "
                           f"setting up the {model} environment", log):
            py = environment(model, lambda args: command(args, model, env, log), log)
        ensure_gpu_memory(model, device, log)
        set_state(model, f"{'smoke test' if smoke else 'running'} on {device} | {logpath.relative_to(ROOT)}")
        chosen = ["--tasks", *tasks] if tasks else []
        if JOB_ANSWERS:
            chosen += ["--answers", JOB_ANSWERS]
        if smoke:
            if command([py, "-u", "scripts/evaluate.py", "--smoke", model, *chosen], model, env, log):
                raise RuntimeError(f"smoke test failed, see {SMOKE}/{model}_SMOKE.txt")
        elif command([py, "-u", "scripts/evaluate.py", model, *chosen], model, env, log):
            raise RuntimeError("evaluation incomplete")


def schedule(models, devices, smoke=False, tasks=None):
    """Place models on GPUs by FREE MEMORY. A GPU takes several models at once, from this command
    and from other commands, while their estimated needs (MODEL_VRAM_GB) fit in the memory it has
    free minus the needs other runs have noted on it (see gpu_notes); when the memory of a GPU
    cannot be read, it runs one model at a time. Models that do not fit wait for a running
    one of this command to finish. tasks = {model: [task, ...]} (default: every task with data)."""
    tasks = tasks or {}
    results, pending = {}, []
    with ExitStack() as stack:
        for model in models:
            # The run's own lock, plus one per (model, task): different tasks of one model may
            # run at once from separate commands, the same task never twice.
            mine = ExitStack()
            # A range (--answers) takes the task lock shared if it can, so a whole-task run cannot
            # start next to it, but it also starts when a whole-task run is already going: it then
            # saves to outputs/parts/ only, and merges once that run has ended (see evaluate.py).
            if JOB_ANSWERS:
                for t in tasks.get(model, ()):
                    mine.enter_context(claim(f"{model}@{t}", shared=True))
            locks = [claim(run_name(model)),
                     *(() if JOB_ANSWERS else (claim(f"{model}@{t}") for t in tasks.get(model, ())))]
            if not all(mine.enter_context(lock) for lock in locks):
                mine.close()
                results[model] = "already active (another command is running it with these tasks)"
                continue
            stack.enter_context(mine)    # hold these locks until the run ends
            stop_file(run_name(model)).unlink(missing_ok=True)
            set_state(model, "queued")
            pending.append(model)
        rows = gpu_table()
        keys = {d: gpu_key(d, rows) for d in devices}

        def room(d):                     # GB free on a GPU minus every run's note (None = unknown)
            free = gpu_free_gb(d, rows)
            return None if free is None else free - GPU_SAFETY_GB - sum(gpu_notes(keys[d]))
        # Most room first; a GPU other commands use is taken too when there is room left on it.
        slots = sorted(devices, key=lambda d: -(room(d) if room(d) is not None else -1e9))[:len(pending)]
        if not slots and pending:
            for m in pending:
                set_state(m, "no free GPU")
            raise RuntimeError("No free allocated GPU. Check CUDA_VISIBLE_DEVICES and active jobs.")

        running = {d: [] for d in slots}
        notes = {}
        cond = threading.Condition()
        lanes = max(1, int(_env_float("BANGLAGEO_MODELS_PER_GPU", MODELS_PER_GPU_DEFAULT)))

        def next_job(device):            # call with cond held: a model, "wait", or None
            with gpu_pick(keys[device]):
                free = gpu_free_gb(device)
                taken = gpu_notes(keys[device])
                for model in pending:
                    if (not taken if free is None
                            else model_need_gb(model) <= free - GPU_SAFETY_GB - sum(taken)):
                        notes[model] = note_gpu(keys[device], run_name(model), model_need_gb(model))
                        return model
            return "wait" if running[device] and pending else None

        def lane(device):
            while True:
                with cond:
                    while True:
                        job = next_job(device)
                        if job != "wait":
                            break
                        cond.wait(5)
                    if job is None:
                        return
                    pending.remove(job)
                    running[device].append(job)
                try:
                    if cancelled(job):
                        raise Stopped
                    launch(job, device, smoke=smoke, tasks=tasks.get(job))
                    result = "smoke test passed" if smoke else "completed"
                except Stopped:
                    result = "stopped"
                except Exception as exc:
                    result = f"failed ({exc}) | see logs/{'smoke' if smoke else 'run'}_{run_name(job)}.log"
                results[job] = result
                set_state(job, result)
                with cond:
                    running[device].remove(job)
                    drop_note(notes.pop(job))
                    cond.notify_all()

        with ThreadPoolExecutor(max_workers=max(1, len(slots) * lanes)) as pool:
            workers = [pool.submit(lane, d) for d in slots for _ in range(lanes)]
            for worker in workers:
                worker.result()
        for model in pending:            # never fitted on any GPU
            results[model] = (f"not started: no GPU had {model_need_gb(model):g} GB free "
                              "(set BANGLAGEO_GPU_MIN_FREE_GB or free some memory)")
            set_state(model, results[model])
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
    parser.add_argument("--answers", metavar="START-END",
                        help="run only these answers of one task, e.g. --tasks mcq_random --answers 1000-2500")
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
    if args.answers:
        if args.action not in MODELS or len(expand_tasks(args.tasks or ())) != 1:
            parser.error("--answers needs one model and one task: MODEL --tasks TASK --answers START-END")
        try:
            args.answers = "{}-{}".format(*parse_answers(args.answers))
        except ValueError as exc:
            parser.error(str(exc))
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
    global JOB_SUFFIX, JOB_ANSWERS
    JOB_ANSWERS = args.answers
    JOB_SUFFIX = "".join("+" + t for t in [*dict.fromkeys(args.tasks or ()), *filter(None, [args.answers])])
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: HALT.set())
    try:
        return schedule(chosen, device_list(min(model_need_gb(m) for m in chosen)), smoke=args.action == "smoke", tasks=plan)
    finally:
        JOB_SUFFIX, JOB_ANSWERS = "", None


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.CalledProcessError, env_tools.SetupError) as exc:
        sys.exit(f"Launcher error: {exc}")