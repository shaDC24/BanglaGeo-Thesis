"""Zero-touch setup helpers for scripts/launch.py (standard library only).

* .env           CODE_BASE/.env (git-ignored) supplies HF_TOKEN etc.
* Python 3.12    found on the machine, or installed privately with uv into
                 CODE_BASE/.tools/python (no root, nothing system-wide changes)
* uv             found on the machine (PATH, ~/.local/bin, ~/.cargo/bin), else the pinned
                 wheel from PyPI (sha256-checked), else uv's official installer, both
                 into CODE_BASE/.tools/uv (PATH and shell files are left alone)
* PyTorch build  chosen from the NVIDIA driver's CUDA version, then verified
                 on the GPU; the next CUDA build is tried if the test fails
* preflight      internet, disk space, GPU driver and Hugging Face access are
                 checked before anything is installed or downloaded
"""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / ".tools"
PYTHON_VERSION = "3.12"
UV_VERSION = "0.13.15"
UV_WHEEL_SHA256_PREFIX = "58264a947daa2a6d"     # manylinux2014_x86_64 wheel of uv 0.13.15
# uv keeps one copy of every package in its cache and hard-links it into each model
# environment. Keeping the cache next to all_venv/ (same disk) is what makes that work, so ten
# environments share one PyTorch instead of holding ten copies.
os.environ.setdefault("UV_CACHE_DIR", str(TOOLS / "uv-cache"))
os.environ.setdefault("UV_LINK_MODE", "hardlink")
TORCH, TORCHVISION = "2.13.0", "0.28.0"
TORCH_INDEX = {                                  # tried in this order for a given driver
    "pypi": None,                                # PyPI default build (CUDA 13)
    "cu128": "https://download.pytorch.org/whl/cu128",
    "cu126": "https://download.pytorch.org/whl/cu126",
}
GPU_TEST = (
    "import torch\n"
    "assert torch.cuda.is_available(), 'torch cannot see the GPU'\n"
    "x = torch.randn(512, 512, device='cuda'); float((x @ x).sum())\n"
    "print('GPU test OK | torch', torch.__version__, '| CUDA', torch.version.cuda,"
    " '|', torch.cuda.get_device_name(0))\n"
)
# Approximate download + environment size per model (GB), for the disk check.
DISK_GB = {"qwen25vl_32b": 75, "gemma3_12b": 32, "glm4_1v_9b": 28, "internvl3_8b": 25,
           "llama32_vision_11b": 30, "minicpmv4_5": 25, "phi4_reasoning_vision_15b": 40,
           "pixtral_12b": 33, "llava_2_8b": 25, "kimi_vl_a3b_instruct": 42}
GATED = {"gemma3_12b", "llama32_vision_11b"}
SHARED_ENV_GB = 12     # PyTorch + CUDA libraries etc., stored once in the uv cache
ENV_GB = 1             # what each model environment adds on top of the shared packages


class SetupError(RuntimeError):
    pass


# --------------------------------------------------------------------- .env
def load_dotenv(path=ROOT / ".env"):
    """KEY=VALUE lines; values already in the environment win. Returns keys set."""
    loaded = []
    if not path.exists():
        return loaded
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    if os.environ.get("HF_TOKEN") and not os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]
    return loaded


def masked(token):
    return f"set (…{token[-4:]})" if token else "NOT set"


# ----------------------------------------------------------------------- uv
def _http(url, timeout=60, method="GET", headers=None):
    req = urllib.request.Request(url, method=method, headers=headers or {})
    return urllib.request.urlopen(req, timeout=timeout)


def find_uv():
    """uv from $UV, our private copy, PATH, or the usual install folders (even if not on PATH)."""
    home = Path.home()
    for cand in (os.environ.get("UV"), str(TOOLS / "uv" / "uv"), str(TOOLS / "uv" / "bin" / "uv"),
                 shutil.which("uv"), str(home / ".local/bin/uv"), str(home / ".cargo/bin/uv")):
        if cand and Path(cand).exists():
            try:
                subprocess.run([cand, "--version"], check=True, capture_output=True)
                return cand
            except (OSError, subprocess.CalledProcessError):
                pass
    return None


def get_uv():
    """uv already on the machine, else a private copy in .tools/uv: the pinned wheel from PyPI
    (sha256-checked), else uv's official installer. Nothing outside CODE_BASE/.tools changes."""
    uv = find_uv()
    if uv:
        return uv
    errors = []
    for source, fetch in (("PyPI", _uv_from_pypi), ("uv installer", _uv_from_installer)):
        try:
            fetch()
        except (SetupError, OSError, urllib.error.URLError, zipfile.BadZipFile, KeyError) as exc:
            errors.append(f"{source}: {exc}")
            continue
        uv = find_uv()
        if uv:
            return uv
        errors.append(f"{source}: no working uv after install")
    raise SetupError("could not get uv (" + "; ".join(errors) + "). Check internet access to "
                     "pypi.org and astral.sh, or install uv and run again")


def _uv_from_installer():
    """uv's official install script, told to install into .tools/uv and leave PATH and
    shell files alone."""
    target = TOOLS / "uv"
    target.mkdir(parents=True, exist_ok=True)
    script = _http(f"https://astral.sh/uv/{UV_VERSION}/install.sh", timeout=60).read()
    env = dict(os.environ, UV_INSTALL_DIR=str(target), UV_UNMANAGED_INSTALL=str(target),
               UV_NO_MODIFY_PATH="1", INSTALLER_NO_MODIFY_PATH="1")
    r = subprocess.run(["sh", "-s", "--", "--quiet"], input=script, env=env, capture_output=True)
    if r.returncode:
        raise SetupError((r.stderr or r.stdout).decode(errors="replace").strip()[-300:] or "installer failed")


def _uv_from_pypi():
    meta = json.load(_http(f"https://pypi.org/pypi/uv/{UV_VERSION}/json"))
    # Pick the Linux x86_64 wheel by its checksum: PyPI's file-name tag order can change.
    wheel = next((f for f in meta["urls"]
                  if f["digests"]["sha256"].startswith(UV_WHEEL_SHA256_PREFIX)), None)
    if wheel is None:
        raise SetupError(f"no uv {UV_VERSION} wheel with the expected checksum on PyPI. "
                         "Install uv yourself (curl -LsSf https://astral.sh/uv/install.sh | sh) and rerun")
    data = _http(wheel["url"], timeout=300).read()
    if hashlib.sha256(data).hexdigest() != wheel["digests"]["sha256"]:
        raise SetupError("uv download corrupted (sha256)")
    target = TOOLS / "uv"
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        (target / "uv").write_bytes(z.read(f"uv-{UV_VERSION}.data/scripts/uv"))
    (target / "uv").chmod((target / "uv").stat().st_mode | stat.S_IEXEC | stat.S_IXGRP)


# ------------------------------------------------------------------- python
def _version(python):
    try:
        out = subprocess.run([python, "-c", "import sys;print('%d.%d' % sys.version_info[:2])"],
                             check=True, capture_output=True, text=True).stdout.strip()
        return out
    except (OSError, subprocess.CalledProcessError):
        return None


def find_python(uv=None):
    """Python 3.12 for the model environments: $PYTHON, PATH, uv-managed copy."""
    os.environ.setdefault("UV_PYTHON_INSTALL_DIR", str(TOOLS / "python"))
    for cand in (os.environ.get("PYTHON"), shutil.which("python" + PYTHON_VERSION)):
        if cand and _version(cand) == PYTHON_VERSION:
            return cand
    if uv:
        r = subprocess.run([uv, "python", "find", PYTHON_VERSION], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    return None


def get_python(uv):
    python = find_python(uv)
    if python:
        return python
    print(f"Python {PYTHON_VERSION} not found: installing a private copy in .tools/python", flush=True)
    r = subprocess.run([uv, "python", "install", PYTHON_VERSION])
    python = find_python(uv) if r.returncode == 0 else None
    if not python:
        raise SetupError(f"could not obtain Python {PYTHON_VERSION} (uv python install failed; "
                         "it needs access to github.com). Install python3.12 or set PYTHON=/path/to/python3.12")
    return python


# --------------------------------------------------------------------- GPU
def driver_cuda():
    """(driver_version, max CUDA version as float) from nvidia-smi, or (None, None)."""
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None, None
    drv = re.search(r"Driver Version:\s*([\d.]+)", out)
    cuda = re.search(r"CUDA Version:\s*([\d.]+)", out)
    return (drv.group(1) if drv else None,
            float(cuda.group(1)) if cuda else None)


def torch_builds(cuda):
    """PyTorch builds to try, best first. BANGLAGEO_TORCH=pypi|cu128|cu126 forces one."""
    forced = os.environ.get("BANGLAGEO_TORCH", "").strip()
    if forced:
        if forced not in TORCH_INDEX:
            raise SetupError(f"BANGLAGEO_TORCH must be one of {list(TORCH_INDEX)}")
        return [forced]
    if cuda is None:
        raise SetupError("nvidia-smi not found or no NVIDIA driver: run inside a GPU allocation")
    if cuda >= 13.0:
        return ["pypi", "cu128", "cu126"]
    if cuda >= 12.8:
        return ["cu128", "cu126"]
    if cuda >= 12.6:
        return ["cu126"]
    raise SetupError(f"NVIDIA driver supports only CUDA {cuda}; PyTorch {TORCH} needs a driver "
                     "for CUDA 12.6 or newer (driver >= 560). Ask the admin to update the driver.")


def requirement_names(req):
    names = set()
    for line in Path(req).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            names.add(re.split(r"[<>=!~\[; ]", line, 1)[0].lower())
    return names


def install_env(model, uv, python, run, py_out=None, root=ROOT, _rebuilt=False):
    """Create/repair all_venv/venv_<model>. `run(args) -> returncode` logs the command.
    Returns the torch build used. Raises SetupError with a readable message.
    `uv pip install -r` never removes packages that left the requirements file (for example
    decord), so an old venv can keep a broken leftover. When `uv pip check` fails on a venv that
    was not built just now, the venv is recreated once and installed again from scratch."""
    venv = root / "all_venv" / ("venv_" + model)
    py = venv / "bin" / "python"
    req = root / "requirements" / f"requirements_{model}.txt"
    stamp = venv / ".banglageo-deps"
    _, cuda = driver_cuda()
    builds = torch_builds(cuda)
    base = hashlib.sha256(req.read_bytes() + (req.parent / "constraints.txt").read_bytes()
                          + PYTHON_VERSION.encode()).hexdigest()
    if stamp.exists():
        saved = stamp.read_text().split()
        if len(saved) == 2 and saved[0] == base and saved[1] in builds and py.exists() \
                and not run([uv, "pip", "check", "--python", str(py)]) \
                and not run([str(py), "-c", GPU_TEST]):
            return saved[1]
        stamp.unlink(missing_ok=True)
    fresh = _rebuilt
    if not py.exists() or _version(str(py)) != PYTHON_VERSION:
        if run([uv, "venv", "--clear", "--seed", "--python", python, str(venv)]):
            raise SetupError("cannot create the environment (check disk space)")
        fresh = True
    with_vision = "torchvision" in requirement_names(req)
    pins = [f"torch=={TORCH}"] + ([f"torchvision=={TORCHVISION}"] if with_vision else [])
    for build in builds:
        index = TORCH_INDEX[build]
        if index:   # CUDA-specific torch first; the requirements then keep it (== matches +cuXXX)
            if run([uv, "pip", "install", "--python", str(py), "--reinstall-package", "torch",
                    *(["--reinstall-package", "torchvision"] if with_vision else []),
                    "--index-url", index, *pins]):
                continue
        elif run([uv, "pip", "install", "--python", str(py), "--reinstall-package", "torch",
                  *(["--reinstall-package", "torchvision"] if with_vision else []), *pins]):
            continue
        if run([uv, "pip", "install", "--python", str(py), "-r", str(req)]):
            raise SetupError(f"installing {req.name} failed (see the log)")
        if run([uv, "pip", "check", "--python", str(py)]):
            if fresh:
                raise SetupError(f"{req.name}: dependency conflict (see the log)")
            print(f"[{model}] old environment has conflicting leftovers: recreating it", file=py_out, flush=True)
            if run([uv, "venv", "--clear", "--seed", "--python", python, str(venv)]):
                raise SetupError("cannot recreate the environment (check disk space)")
            return install_env(model, uv, python, run, py_out, root, _rebuilt=True)
        if not run([str(py), "-c", GPU_TEST]):
            stamp.write_text(f"{base} {build}\n")
            return build
        print(f"[{model}] torch build '{build}' cannot use this GPU, trying the next one", file=py_out, flush=True)
    raise SetupError(f"no PyTorch build in {builds} works with this GPU/driver (CUDA {cuda}); "
                     "see the log, or set BANGLAGEO_TORCH")


# --------------------------------------------------------------- preflight
def model_ids(models):
    """Hub ids read from the adapter sources (no torch import). Env overrides win."""
    ids = {}
    for m in models:
        src = (ROOT / "models" / f"{m}.py").read_text(encoding="utf-8")
        env = re.search(r'MODEL_ID\s*=\s*os\.environ\.get\(\s*"(\w+)"\s*,\s*"([^"]+)"', src)
        plain = re.search(r'^\s*MODEL_ID\s*=\s*"([^"]+)"', src, re.M)
        ids[m] = (os.environ.get(env.group(1)) or env.group(2)) if env else plain.group(1)
        if m == "kimi_vl_a3b_instruct" and os.environ.get("KIMI_MODEL_PATH"):
            ids[m] = os.environ["KIMI_MODEL_PATH"]
    return ids


def hf_access(repo, token):
    """'ok' or a reason. Local paths are accepted as is."""
    if Path(repo).exists():
        return "ok"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    url = f"{os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}/{repo}/resolve/main/config.json"
    try:
        _http(url, timeout=30, method="HEAD", headers=headers)
        return "ok"
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            return ("no access: accept the licence at https://huggingface.co/" + repo +
                    (" with the account that made HF_TOKEN" if token else " and put HF_TOKEN in CODE_BASE/.env"))
        if e.code == 404:
            return "repository not found (check the model id)"
        return f"HTTP {e.code}"
    except (urllib.error.URLError, OSError) as e:
        return f"cannot reach Hugging Face ({e})"


def cached(repo):
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get(
        "HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    return (hub / ("models--" + repo.replace("/", "--"))).exists()


def preflight(models, fix=True):
    """Check everything that can stop a run, before installing anything.
    fix=False (bash run.sh check) only reports. Returns (uv, python, problems)."""
    rows, problems = [], []

    def item(name, ok, detail):
        rows.append(f"  {'OK  ' if ok else 'FAIL'} {name:<22} {detail}")
        if not ok:
            problems.append(f"{name}: {detail}")

    load_dotenv()
    token = os.environ.get("HF_TOKEN", "")
    item(".env", True, f"found: {ROOT / '.env'}" if (ROOT / ".env").exists()
         else "not found (optional; HF_TOKEN may come from the shell). See .env.example")
    drv, cuda = driver_cuda()
    try:
        builds = torch_builds(cuda)
        item("NVIDIA driver", True, f"{drv} (CUDA {cuda}) -> PyTorch build order {builds}")
    except SetupError as e:
        item("NVIDIA driver", False, str(e))
    for name, url in (("internet: PyPI", "https://pypi.org/simple/pip/"),
                      ("internet: HuggingFace", "https://huggingface.co/api/models/openai-community/gpt2")):
        try:
            _http(url, timeout=20)
            item(name, True, "reachable")
        except (urllib.error.URLError, OSError) as e:
            item(name, False, f"unreachable ({e})")
    uv = python = None
    try:
        uv = get_uv() if fix else find_uv()
        item("uv", True, uv or f"not found -> will download uv {UV_VERSION} from PyPI")
    except (SetupError, OSError, StopIteration, urllib.error.URLError) as e:
        item("uv", False, f"cannot obtain uv ({e})")
    try:
        python = find_python(uv)
        if not python and fix and uv:
            python = get_python(uv)
        item(f"Python {PYTHON_VERSION}", bool(python) or not fix,
             python or "not found -> will install a private copy in .tools/python")
    except SetupError as e:
        item(f"Python {PYTHON_VERSION}", False, str(e))
    ids = model_ids(models)
    weights = 0
    for m in models:
        repo = ids[m]
        status = hf_access(repo, token)
        item(f"model {m}", status == "ok", f"{repo}: {status}" + (" (cached)" if cached(repo) else ""))
        weights += 0 if cached(repo) else DISK_GB.get(m, 30)
    # Environments: the shared packages (PyTorch + CUDA libraries) once, then ENV_GB for each
    # model environment not built yet. To start, one model must fit: its environment and, if
    # it is not downloaded yet, its weights. Below the full estimate the check only warns:
    # a run that fills the disk stops cleanly and continues after space is freed.
    built = [m for m in models if (ROOT / "all_venv" / f"venv_{m}" / ".banglageo-deps").exists()]
    shared = 0 if built and (TOOLS / "uv-cache").exists() else SHARED_ENV_GB
    envs, env_start = shared + ENV_GB * (len(models) - len(built)), shared + ENV_GB
    to_download = [DISK_GB.get(m, 30) for m in models if not cached(ids[m])]
    weights_start = max(to_download, default=0)
    if any(m in GATED for m in models):
        item("HF_TOKEN", bool(token), masked(token) if token else
             "NOT set: Gemma and Llama are gated. Put HF_TOKEN=hf_... in CODE_BASE/.env")
    hf_dir = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hf_dir.mkdir(parents=True, exist_ok=True)
    if os.stat(ROOT).st_dev == os.stat(hf_dir).st_dev:
        checks = [("disk", ROOT, envs + weights, env_start + weights_start)]
    else:
        checks = [("disk: CODE_BASE", ROOT, envs, env_start),
                  ("disk: HF cache", hf_dir, weights, weights_start)]
    for label, path, need, start in checks:
        free = shutil.disk_usage(path).free / 2**30
        ok = free >= start
        item(label, ok, f"{free:.0f} GB free at {path}; about {need} GB needed for all selected models"
             + ("" if ok else f", at least {start} GB to start"))
        if ok and free < need:
            rows.append(f"  WARN {label:<20} under the ~{need} GB for every model: free more space, "
                        "or the run stops when the disk is full (rerun to continue)")
    print("Preflight\n" + "\n".join(rows), flush=True)
    return uv, python, problems