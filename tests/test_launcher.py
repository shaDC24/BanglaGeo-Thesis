"""Offline launcher tests. No Hugging Face downloads, API requests or GPU calls."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import csv
import io
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import launch, evaluate
from common import runner
from common.dataset import find_task_files, task_type
from common.prompts import PROMPT_TYPES_BY_QUESTION_TYPE


class LauncherTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.state = self.root / "logs/launcher"
        self.state.mkdir(parents=True)
        (self.root / "configs").mkdir()
        shutil.copyfile(ROOT / "configs/experiments.txt", self.root / "configs/experiments.txt")
        for name, value in (("ROOT", self.root), ("STATE", self.state)):
            swap = patch.object(launch, name, value)
            swap.start()
            self.addCleanup(swap.stop)
        quiet = redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_allocations(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,1,GPU-a,1"}):
            self.assertEqual(launch.device_list(), ["3", "1", "GPU-a"])
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            self.assertEqual(launch.device_list(), [])
        with patch.dict(os.environ, {}, clear=True), patch.object(
                launch.subprocess, "check_output", side_effect=self._smi(
                    "0, GPU-x, 81920, 300\n1, GPU-y, 81920, 100\n", "")):
            self.assertEqual(launch.device_list(), ["GPU-y", "GPU-x"])   # most free memory first

    @staticmethod
    def _smi(gpus, apps):
        def fake(cmd, text=True):
            return apps if "--query-compute-apps=gpu_uuid,pid" in cmd else gpus
        return fake

    def test_gpus_are_chosen_by_free_memory(self):
        gpus = ("0, GPU-0, 81920, 60000\n"     # someone else uses 60 GB, 20 GB still free
                "1, GPU-1, 81920, 500\n"       # almost empty
                "2, GPU-2, 81920, 900\n"       # a process runs on it, but 80 GB are free
                "3, GPU-3, 81920, [N/A]\n"     # MIG / unknown memory
                "4, GPU-4, 81920, 79000\n")    # only 2.8 GB free: too little
        apps = "GPU-2, 4242\n"
        with patch.dict(os.environ, {}, clear=True), \
                patch.object(launch.subprocess, "check_output", side_effect=self._smi(gpus, apps)):
            # processes of other users no longer exclude a GPU; unknown memory goes last
            self.assertEqual(launch.device_list(), ["GPU-1", "GPU-2", "GPU-0", "GPU-3"])
            # a large model (need 24 GB) does not fit on GPU-0 (20 GB free)
            self.assertEqual(launch.device_list(24), ["GPU-1", "GPU-2", "GPU-3"])
        with patch.dict(os.environ, {"BANGLAGEO_GPU_MIN_FREE_GB": "1"}, clear=True), \
                patch.object(launch.subprocess, "check_output", side_effect=self._smi(gpus, apps)):
            self.assertIn("GPU-4", launch.device_list())
        with patch.dict(os.environ, {}, clear=True), patch.object(
                launch.subprocess, "check_output",
                side_effect=self._smi("0, GPU-0, 81920, 80000\n", "")), \
                self.assertRaisesRegex(RuntimeError, "no GPU has"):
            launch.device_list()
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):   # explicit choice is kept
            self.assertEqual(launch.device_list(), ["0"])

    def test_models_share_a_gpu_when_memory_allows(self):
        @contextmanager
        def claim(_):
            yield True
        gpus = [{"index": "0", "uuid": "GPU-0", "total": 80.0, "used": 30.0, "procs": 3}]
        starts, live, peak = [], [], [0]
        lock = threading.Lock()
        def worker(model, device, smoke=False, tasks=None):
            with lock:
                live.append(model); starts.append((model, device)); peak[0] = max(peak[0], len(live))
            time.sleep(0.2)
            with lock:
                live.remove(model)
        models = ["gemma3_12b", "glm4_1v_9b", "internvl3_8b", "qwen25vl_32b"]   # 12+10+10+24 = 56 > 49 free
        with patch.object(launch, "claim", claim), patch.object(launch, "launch", worker), \
                patch.object(launch, "gpu_table", return_value=gpus), \
                patch.dict(os.environ, {}, clear=True):
            self.assertEqual(launch.schedule(models, ["GPU-0"]), 0)
        self.assertCountEqual([m for m, _ in starts], models)       # all of them ran
        self.assertGreaterEqual(peak[0], 2)                          # in parallel on one GPU
        self.assertLess(peak[0], 4)                                  # but never over the free memory

    def test_commands_share_a_gpu_when_memory_allows(self):
        gpus = [{"index": "0", "uuid": "GPU-0", "total": 80.0, "used": 15.0, "procs": 1}]
        started = []
        with patch.object(launch, "launch", lambda job, device, **k: started.append(device)), \
                patch.object(launch, "gpu_table", return_value=gpus), \
                patch.dict(os.environ, {}, clear=True):
            key = launch.gpu_key("0")
            self.assertEqual(key, launch.gpu_key("GPU-0"))           # index or UUID: same GPU
            other = launch.note_gpu(key, "kimi_vl_a3b_instruct+entailment", 14)   # another command
            # 65 GB free - 1 GB margin - 14 GB noted = 50 GB: a second Kimi (14 GB) fits
            self.assertEqual(launch.schedule(["kimi_vl_a3b_instruct"], ["GPU-0"]), 0)
            self.assertEqual(started, ["GPU-0"])
            self.assertEqual(launch.gpu_notes(key), [14.0])           # its own note is gone again
            more = [launch.note_gpu(key, f"x{i}", 14) for i in range(3)]   # 50 - 42 = 8 GB left
            self.assertEqual(launch.schedule(["kimi_vl_a3b_instruct"], ["GPU-0"]), 1)
            self.assertEqual(len(started), 1)                        # did not fit: not started
            for note in [other, *more]:
                launch.drop_note(note)
            self.assertEqual(launch.gpu_notes(key), [])
            (self.state / f"{key}+crashed.res").write_text("14")    # no lock held: ignored
            self.assertEqual(launch.gpu_notes(key), [])

    def test_model_that_never_fits_is_reported(self):
        @contextmanager
        def claim(_):
            yield True
        gpus = [{"index": "0", "uuid": "GPU-0", "total": 80.0, "used": 70.0, "procs": 1}]
        with patch.object(launch, "claim", claim), patch.object(launch, "launch", lambda *a, **k: None), \
                patch.object(launch, "gpu_table", return_value=gpus), \
                patch.dict(os.environ, {}, clear=True):
            self.assertEqual(launch.schedule(["qwen25vl_32b"], ["GPU-0"]), 1)

    def test_wait_for_memory_before_load(self):
        with patch.object(launch, "gpu_free_gb", side_effect=[3.0, 20.0]), \
                patch.object(launch.time, "sleep"), patch.dict(os.environ, {}, clear=True):
            launch.ensure_gpu_memory("gemma3_12b", "0")      # waits once, then passes
        with patch.object(launch, "gpu_free_gb", return_value=3.0), \
                patch.object(launch.time, "sleep"), \
                patch.dict(os.environ, {"BANGLAGEO_GPU_WAIT_MIN": "0"}, clear=True), \
                self.assertRaisesRegex(RuntimeError, "still has only"):
            launch.ensure_gpu_memory("gemma3_12b", "0")
        with patch.object(launch, "gpu_free_gb", return_value=None):   # unknown memory: no block
            launch.ensure_gpu_memory("gemma3_12b", "0")
        # the safety margin is kept free ON TOP of the need (12 GB + 1 GB for gemma3_12b)
        with patch.object(launch, "gpu_free_gb", return_value=11.5), \
                patch.object(launch.time, "sleep"), \
                patch.dict(os.environ, {"BANGLAGEO_GPU_WAIT_MIN": "0"}, clear=True), \
                self.assertRaisesRegex(RuntimeError, "still has only"):
            launch.ensure_gpu_memory("gemma3_12b", "0")               # below the need
        with patch.object(launch, "gpu_free_gb", return_value=12.5), \
                patch.object(launch.time, "sleep"), \
                patch.dict(os.environ, {"BANGLAGEO_GPU_WAIT_MIN": "0"}, clear=True), \
                self.assertRaisesRegex(RuntimeError, "still has only"):
            launch.ensure_gpu_memory("gemma3_12b", "0")               # need met, margin not
        with patch.object(launch, "gpu_free_gb", return_value=13.0), \
                patch.dict(os.environ, {}, clear=True):
            launch.ensure_gpu_memory("gemma3_12b", "0")               # need + margin: loads

    def _env_fixture(self, req_text="-c constraints.txt\ntorch\ntorchvision\n"):
        (self.root / "requirements").mkdir(exist_ok=True)
        (self.root / "requirements/requirements_gemma3_12b.txt").write_text(req_text)
        (self.root / "requirements/constraints.txt").write_text("torch==2.13.0\n")
        calls = []
        def execute(cmd, fail=()):
            calls.append(cmd)
            if cmd[1:2] == ["venv"]:
                py = Path(cmd[-1]) / "bin/python"
                py.parent.mkdir(parents=True, exist_ok=True)
                py.touch()
            return 1 if any(f(cmd) for f in fail) else 0
        return calls, execute

    def test_env_setup_reuse_and_repair(self):
        calls, execute = self._env_fixture()
        with patch.object(launch.env_tools, "driver_cuda", return_value=("590", 13.0)), \
                patch.object(launch.env_tools, "_version", return_value="3.12"), \
                patch.dict(launch.TOOLCHAIN, {"uv": "uv", "python": "python3.12"}):
            launch.environment("gemma3_12b", execute)
            kinds = [c[1:3] for c in calls]
            self.assertIn(["venv", "--clear"], kinds)
            self.assertTrue(any("-r" in c for c in calls))
            self.assertTrue(any(c[1:2] == ["-c"] for c in calls))          # GPU test ran
            stamp = self.root / "all_venv/venv_gemma3_12b/.banglageo-deps"
            self.assertTrue(stamp.read_text().strip().endswith(" pypi"))
            calls.clear()
            launch.environment("gemma3_12b", execute)                   # reuse: check + GPU test only
            self.assertEqual(len(calls), 2)
            (self.root / "requirements/constraints.txt").write_text("changed")
            calls.clear()
            launch.environment("gemma3_12b", execute)                   # changed pins -> reinstall
            self.assertTrue(any("-r" in c for c in calls))

    def test_env_with_stale_leftover_is_recreated_once(self):
        calls, execute = self._env_fixture()
        state = {"checks": 0}
        def run(cmd):
            if cmd[1:3] == ["pip", "check"]:
                state["checks"] += 1
                if state["checks"] == 1:                   # old venv: e.g. decord left over
                    calls.append(cmd)
                    return 1
            return execute(cmd)
        (self.root / "all_venv/venv_gemma3_12b/bin").mkdir(parents=True)
        (self.root / "all_venv/venv_gemma3_12b/bin/python").touch()
        with patch.object(launch.env_tools, "driver_cuda", return_value=("590", 13.0)), \
                patch.object(launch.env_tools, "_version", return_value="3.12"), \
                patch.dict(launch.TOOLCHAIN, {"uv": "uv", "python": "python3.12"}):
            launch.environment("gemma3_12b", run)          # conflict -> venv --clear -> installed again
            self.assertEqual(sum(c[1:3] == ["venv", "--clear"] for c in calls), 1)
            self.assertEqual(state["checks"], 2)
            stamp = self.root / "all_venv/venv_gemma3_12b/.banglageo-deps"
            self.assertTrue(stamp.exists())
            state["checks"] = -10                          # a conflict in a fresh venv is final
            stamp.unlink()
            with self.assertRaisesRegex(launch.env_tools.SetupError, "dependency conflict"):
                launch.environment("gemma3_12b", lambda c: 1 if c[1:3] == ["pip", "check"] else execute(c))

    def test_env_falls_back_to_next_torch_build(self):
        calls, execute = self._env_fixture()
        state = {"gpu_tests": 0}
        def run(cmd):
            if cmd[1:2] == ["-c"]:
                state["gpu_tests"] += 1
                calls.append(cmd)
                return 1 if state["gpu_tests"] == 1 else 0              # CUDA-13 build fails on this GPU
            return execute(cmd)
        with patch.object(launch.env_tools, "driver_cuda", return_value=("590", 13.0)), \
                patch.object(launch.env_tools, "_version", return_value="3.12"), \
                patch.dict(launch.TOOLCHAIN, {"uv": "uv", "python": "python3.12"}):
            launch.environment("gemma3_12b", run)
        self.assertTrue(any("https://download.pytorch.org/whl/cu128" in c for c in calls))
        stamp = self.root / "all_venv/venv_gemma3_12b/.banglageo-deps"
        self.assertTrue(stamp.read_text().strip().endswith(" cu128"))

    def test_torch_builds_and_old_driver(self):
        et = launch.env_tools
        self.assertEqual(et.torch_builds(13.1)[0], "pypi")
        self.assertEqual(et.torch_builds(12.8), ["cu128", "cu126"])
        self.assertEqual(et.torch_builds(12.6), ["cu126"])
        with self.assertRaisesRegex(et.SetupError, "driver"):
            et.torch_builds(12.2)
        with patch.dict(os.environ, {"BANGLAGEO_TORCH": "cu126"}):
            self.assertEqual(et.torch_builds(13.0), ["cu126"])
        req = self.root / "r.txt"
        req.write_text("-c constraints.txt\ntorch\npandas  # comment\nhuggingface_hub>=0.30,<1.0\n")
        self.assertEqual(et.requirement_names(req), {"torch", "pandas", "huggingface_hub"})

    def test_dotenv_and_model_ids(self):
        et = launch.env_tools
        env = self.root / ".env"
        env.write_text("# comment\nHF_TOKEN=hf_test1234\nexport HF_HOME='/tmp/hf'\nEMPTY=\n")
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(et.load_dotenv(env), ["HF_TOKEN", "HF_HOME"])
            self.assertEqual(os.environ["HUGGING_FACE_HUB_TOKEN"], "hf_test1234")
            self.assertEqual(et.masked("hf_test1234"), "set (…1234)")
        with patch.dict(os.environ, {"HF_TOKEN": "shell"}, clear=True):
            et.load_dotenv(env)
            self.assertEqual(os.environ["HF_TOKEN"], "shell")              # shell wins
        ids = et.model_ids(list(launch.MODELS))
        self.assertEqual(ids["gemma3_12b"], "google/gemma-3-12b-it")
        self.assertEqual(ids["llava_2_8b"], "lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct")
        self.assertTrue(all("/" in v for v in ids.values()))

    def test_preflight_blocks_start(self):
        with patch.object(launch.env_tools, "preflight",
                          return_value=(None, None, ["HF_TOKEN: NOT set"])), \
                patch.object(launch, "schedule") as sched, \
                patch.object(sys, "argv", ["launch.py", "gemma3_12b"]):
            self.assertEqual(launch.main(), 2)
            sched.assert_not_called()

    def test_all_and_individual(self):
        @contextmanager
        def claim(_):
            yield True
        starts = []
        barrier = threading.Barrier(3, timeout=5)
        def worker(model, device, smoke=False, tasks=None):
            starts.append((model, device))
            if model in launch.MODELS[:3]:
                barrier.wait()
            if model == launch.MODELS[0]:
                raise RuntimeError("mocked failure")
        with patch.object(launch, "claim", claim), patch.object(launch, "launch", worker):
            self.assertEqual(launch.schedule(launch.MODELS, ["0", "1", "2"]), 1)
            self.assertEqual({g for _, g in starts[:3]}, {"0", "1", "2"})
            self.assertCountEqual([m for m, _ in starts], launch.MODELS)
            starts.clear()
            self.assertEqual(launch.schedule([launch.MODELS[-1]], ["4"]), 0)
            self.assertEqual(starts, [(launch.MODELS[-1], "4")])

    @unittest.skipUnless(os.name == "posix", "Linux flock")
    def test_duplicate_and_stop(self):
        name = launch.MODELS[0]
        with launch.claim(name) as first, launch.claim(name) as second:
            self.assertTrue(first)
            self.assertFalse(second)
            launch.control([name], stop=True)
            self.assertTrue(launch.cancelled(name))

    def fixture(self):
        """A copy of data/ with only the first item of every task file that exists.
        Returns the number of model calls one full pass needs."""
        data = self.root / launch.DATA
        data.mkdir()
        (self.root / "common").mkdir()
        shutil.copyfile(ROOT / "common/prompts.py", self.root / "common/prompts.py")
        present, _ = find_task_files(str(ROOT / launch.DATA))
        self.assertTrue(present, "data/ holds no task CSV")
        for path in map(Path, present.values()):
            with path.open(encoding="utf-8-sig", newline="") as f:
                row = next(csv.DictReader(f))
            with (data / path.name).open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            if "Diagram_Image" in row:
                pic = Path(row["Diagram_Image"])
                (data / pic.parent).mkdir(exist_ok=True)
                shutil.copyfile(ROOT / launch.DATA / pic, data / pic)
        return sum(len(PROMPT_TYPES_BY_QUESTION_TYPE[task_type(t)]) for t in present)

    def test_inference_resume_retry_export(self):
        calls = self.fixture()
        model = "gemma3_12b"
        adapter = Mock(IS_THINKING_MODEL=False, last_n_new_tokens=5,
                       MAX_NEW_TOKENS_BY_PROMPT={"bangla": 100, "cot": 100, "zero_shot": 20})
        adapter.load_model.return_value = (None, None)
        adapter.run_inference.side_effect = ["[ERROR] retry"] + ["Answer: 1"] * calls
        with patch.object(runner, "torch") as torch, patch.object(
                evaluate, "get_adapter", return_value=adapter), patch.object(
                runner, "_print_env"), patch.object(runner, "preflight"):
            torch.cuda.device_count.return_value = 1
            evaluate.evaluate(model, self.root)
            self.assertEqual(adapter.run_inference.call_count, calls + 1)
            human = self.root / launch.HUMAN
            for task in evaluate.plan(model, self.root):
                raw = Path(task.out_path)
                self.assertEqual(len(runner.read_checkpoint(raw)), len(task.prompt_types))
                bn = runner.read_checkpoint(human / raw.name)
                self.assertEqual(len(bn), 3 if task.question_type == "visual_problem" else 1)
                with (human / "metrics" / Path(task.metrics_out_path).name).open(
                        encoding="utf-8-sig", newline="") as f:
                    overall = next(r for r in csv.DictReader(f) if r["prompt_type"] == "ALL")
                self.assertEqual(int(overall["n_samples"]), len(bn))
            raw = Path(evaluate.plan(model, self.root)[0].out_path)
            (human / raw.name).unlink()
            evaluate.evaluate(model, self.root)
            self.assertTrue((human / raw.name).exists())
            self.assertEqual(adapter.run_inference.call_count, calls + 1)
            rows = runner.read_checkpoint(raw)
            runner._write(rows[:-1], raw)
            adapter.run_inference.side_effect = ["Answer: 1"]
            evaluate.evaluate(model, self.root)
            self.assertEqual(adapter.run_inference.call_count, calls + 2)
            runner._write(rows + [rows[0]], raw)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                evaluate.evaluate(model, self.root)
            runner._write(rows, raw)
            data_csv = Path(evaluate.plan(model, self.root)[0].csv_path)
            data_csv.write_bytes(data_csv.read_bytes() + b"\n")        # same items, changed file
            with self.assertRaisesRegex(ValueError, "changed since it was made"):
                evaluate.evaluate(model, self.root)

    def test_answer_ranges_merge_into_main_output(self):
        self.fixture()
        source = Path(find_task_files(str(ROOT / launch.DATA))[0]["mcq_random"])
        with source.open(encoding="utf-8-sig", newline="") as f:
            items = [row for row, _ in zip(csv.DictReader(f), range(10))]     # 40 answers
        with (self.root / launch.DATA / source.name).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
        model, only = "kimi_vl_a3b_instruct", ["mcq_random"]
        adapter = Mock(IS_THINKING_MODEL=False, last_n_new_tokens=5,
                       MAX_NEW_TOKENS_BY_PROMPT={"bangla": 100, "cot": 100, "zero_shot": 20})
        adapter.load_model.return_value = (None, None)
        adapter.run_inference.return_value = "Answer: A"
        raw = self.root / launch.RAW / f"{model}_mcq_random_raw.csv"
        calls = adapter.run_inference
        with patch.object(runner, "torch") as torch, patch.object(
                evaluate, "get_adapter", return_value=adapter), patch.object(
                runner, "_print_env"), patch.object(runner, "preflight"):
            torch.cuda.device_count.return_value = 1
            evaluate.evaluate(model, self.root, only)
            self.assertEqual(calls.call_count, 40)
            full = runner.read_checkpoint(raw)
            runner._write(full[:12], raw)                 # stopped after 12 answers
            calls.reset_mock()
            evaluate.evaluate(model, self.root, only, "26-40")
            self.assertEqual(calls.call_count, 15)
            self.assertEqual(len(runner.read_checkpoint(raw)), 27)
            evaluate.evaluate(model, self.root, only, "10-25")            # 10-12 already done
            self.assertEqual(calls.call_count, 15 + 13)
            merged = runner.read_checkpoint(raw)
            self.assertEqual([(r["uid"], r["prompt_type"]) for r in merged],
                             [(r["uid"], r["prompt_type"]) for r in full])
            self.assertTrue((self.root / launch.RESULTS / f"{model}_mcq_random_metrics.csv").exists())
            evaluate.evaluate(model, self.root, only, "10-25")            # nothing left to do
            self.assertEqual(calls.call_count, 28)
            part = self.root / launch.PARTS / f"{model}_mcq_random_26-40_raw.csv"
            runner._write(runner.read_checkpoint(part)[:5], part)          # interrupted range
            runner._write(full[:25], raw)
            evaluate.evaluate(model, self.root, only, "26-40")
            self.assertEqual(calls.call_count, 28 + 10)
            self.assertEqual(len(runner.read_checkpoint(raw)), 40)
            runner._write(full[:25], raw)
            with launch.claim(f"{model}@mcq_random") as whole:           # a whole-task run is going
                self.assertTrue(whole)
                evaluate.evaluate(model, self.root, only, "26-40")
                self.assertEqual(len(runner.read_checkpoint(raw)), 25)    # kept in parts/ only
            evaluate.evaluate(model, self.root, only, "26-40")            # after it ends: merged
            self.assertEqual(calls.call_count, 38)
            self.assertEqual(len(runner.read_checkpoint(raw)), 40)
            with self.assertRaisesRegex(ValueError, "only 40 answers"):
                evaluate.evaluate(model, self.root, only, "30-41")

    def test_answer_ranges_command_line_and_locks(self):
        model = "kimi_vl_a3b_instruct"
        base = [model, "--tasks", "mcq_random", "--answers"]
        self.assertEqual(launch.main([*base, "1000-2500", "--parse-only"]), 0)
        for bad in ([*base, "2500-1000"], [*base, "0-5"], [*base, "x"], [model, "--answers", "1-5"],
                    [model, "--tasks", "mcq", "--answers", "1-5"]):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                launch.main([*bad, "--parse-only"])
        with launch.claim("t", shared=True) as one, launch.claim("t", shared=True) as two:
            self.assertTrue(one and two)                   # two ranges run together
            with launch.claim("t") as whole:
                self.assertFalse(whole)                    # a whole-task run cannot start next to them
        with launch.claim("t"), launch.claim("t", shared=True) as part:
            self.assertFalse(part)                         # (a range still starts, see schedule())

    def test_new_task_file_can_be_added(self):
        self.fixture()
        present, _ = find_task_files(str(self.root / launch.DATA))
        first = next(iter(present))
        digests = {f"m_{t}_raw.csv": "a" for t in present}
        evaluate.check_config("gemma3_12b", self.root, {k: v for k, v in digests.items()
                                                        if first in k})
        evaluate.check_config("gemma3_12b", self.root, digests)       # more tasks later: allowed

    def test_smoke_writes_only_smoke_folder(self):
        calls = self.fixture()
        model = "gemma3_12b"
        adapter = Mock(IS_THINKING_MODEL=False, last_n_new_tokens=5,
                       MAX_NEW_TOKENS_BY_PROMPT={"bangla": 100, "cot": 100, "zero_shot": 20})
        adapter.load_model.return_value = (None, None)
        adapter.run_inference.return_value = "Answer: 1"
        with patch.object(runner, "torch") as torch, patch.object(
                evaluate, "get_adapter", return_value=adapter), patch.object(
                runner, "_print_env"), patch.object(runner, "preflight"):
            torch.cuda.device_count.return_value = 1
            torch.cuda.max_memory_allocated.return_value = 0
            evaluate.smoke(model, self.root, items=1)
            self.assertEqual(adapter.run_inference.call_count, calls)
            self.assertFalse((self.root / launch.RAW).exists())
            self.assertFalse((self.root / launch.HUMAN).exists())
            report = (self.root / launch.SMOKE / f"{model}_SMOKE.txt").read_text()
            self.assertIn("RESULT: PASSED", report)
            self.assertEqual(len(list((self.root / launch.SMOKE / "model_raw_output").glob("*_raw.csv"))),
                             len(evaluate.plan(model, self.root)))
            adapter.run_inference.return_value = "[ERROR] boom"
            with self.assertRaisesRegex(RuntimeError, "smoke test failed"):
                evaluate.smoke(model, self.root, items=1)

    def test_status_counts_real_rows(self):
        self.fixture()
        (self.root / launch.EXPERIMENTS).write_text(launch.MODELS[0] + "\n")
        out = io.StringIO()
        with redirect_stdout(out):
            launch.control([launch.MODELS[0]])
        present, _ = find_task_files(str(self.root / launch.DATA))
        target = sum(len(PROMPT_TYPES_BY_QUESTION_TYPE[task_type(t)]) for t in present)
        self.assertIn(f"0/{target}", out.getvalue())

    def test_experiments_file(self):
        path = self.root / launch.EXPERIMENTS
        path.write_text("# comment\n"
                        "gemma3_12b   word_problem mcq   # trailing comment\n"
                        "# glm4_1v_9b entailment\n"
                        "pixtral_12b\n")
        plan = launch.read_experiments()
        self.assertEqual(plan, {"gemma3_12b": ["mcq_original", "mcq_random", "word_problem"],
                                "pixtral_12b": list(launch.TASK_ORDER)})
        self.assertEqual(launch.tasks_for(["gemma3_12b", "glm4_1v_9b"]),
                         {"gemma3_12b": plan["gemma3_12b"], "glm4_1v_9b": list(launch.TASK_ORDER)})
        self.assertEqual(launch.tasks_for(["gemma3_12b"], ["entailment"]),
                         {"gemma3_12b": ["entailment"]})                 # --tasks wins
        for bad, message in (("gemma3_12b wordproblem\n", "unknown task"),
                             ("gemma3 entailment\n", "unknown model"),
                             ("gemma3_12b\ngemma3_12b\n", "twice"),
                             ("# nothing\n", "no model"),
                             ("gpt_luna_6 entailment\n", "unknown model")):
            path.write_text(bad)
            with self.assertRaisesRegex(ValueError, message):
                launch.read_experiments()

    def test_command_line(self):
        (self.root / launch.EXPERIMENTS).write_text("gemma3_12b entailment\npixtral_12b\n")
        ok = ["all", "gemma3_12b", "all --tasks word_problem mcq", "smoke all --tasks entailment",
              "smoke pixtral_12b", "check", "check gemma3_12b --tasks mcq", "status", "stop all"]
        for line in ok:
            self.assertEqual(launch.main(line.split() + ["--parse-only"]), 0, line)
        bad = ["gemma", "all --tasks wordproblem", "smoke", "all gemma3_12b", "stop",
               "status --tasks mcq", "all --tasks"]
        for line in bad:
            with self.assertRaises(SystemExit, msg=line), redirect_stderr(io.StringIO()):
                launch.main(line.split() + ["--parse-only"])
        with patch.object(launch.env_tools, "preflight", return_value=("uv", "py", [])), \
                patch.object(launch, "report_data", return_value=[]), \
                patch.object(launch, "device_list", return_value=["0"]), \
                patch.object(launch, "schedule", return_value=0) as sched, \
                patch.object(launch.signal, "signal"):
            launch.main(["all"])
            self.assertEqual(sched.call_args.args[0], ["gemma3_12b", "pixtral_12b"])
            self.assertEqual(sched.call_args.kwargs["tasks"],
                             {"gemma3_12b": ["entailment"], "pixtral_12b": list(launch.TASK_ORDER)})
            launch.main(["pixtral_12b", "--tasks", "word_problem"])
            self.assertEqual(sched.call_args.kwargs["tasks"], {"pixtral_12b": ["word_problem"]})

    def test_find_task_files(self):
        data = self.root / "d"
        data.mkdir()
        for name in ("word_problem_1000.csv", "mcq_random_1000.csv", "notes.txt",
                     "word_problems_old.xlsx", "entailmentX.csv"):
            (data / name).write_text("a\n1\n")
        present, missing = find_task_files(str(data))
        self.assertEqual({t: Path(p).name for t, p in present.items()},
                         {"mcq_random": "mcq_random_1000.csv", "word_problem": "word_problem_1000.csv"})
        self.assertEqual(missing, ["visual_problem", "mcq_original", "entailment"])
        (data / "word_problem_500.csv").write_text("a\n1\n")
        with self.assertRaisesRegex(ValueError, "2 files for word_problem"):
            find_task_files(str(data))

    def test_plan_only_some_tasks(self):
        self.fixture()
        present, _ = find_task_files(str(self.root / launch.DATA))
        first = next(iter(present))
        tasks = evaluate.plan("gemma3_12b", self.root, tasks=[first])
        self.assertEqual([Path(t.out_path).name for t in tasks], [f"gemma3_12b_{first}_raw.csv"])
        Path(present[first]).unlink()                                   # that task now has no file
        with self.assertRaisesRegex(ValueError, "has a CSV"):
            evaluate.plan("gemma3_12b", self.root, tasks=[first])

    def test_launch_passes_tasks(self):
        seen = []
        def command(args, *_):
            seen.append(args)
            return 0
        (self.root / "logs").mkdir(exist_ok=True)
        with patch.object(launch, "command", command), \
                patch.object(launch, "environment", return_value="py"):
            launch.launch("gemma3_12b", "0", tasks=["word_problem"])
            launch.launch("gemma3_12b", "0", smoke=True)
        self.assertEqual(seen[0][-3:], ["gemma3_12b", "--tasks", "word_problem"])
        self.assertEqual(seen[1][-2:], ["--smoke", "gemma3_12b"])

    def test_get_uv_falls_back_to_installer(self):
        et = launch.env_tools
        tools = self.root / ".tools"
        def installer_ok(*args, **kwargs):           # the install script puts uv in .tools/uv
            (tools / "uv").mkdir(parents=True, exist_ok=True)
            (tools / "uv" / "uv").write_text("#!/bin/sh\necho uv 0.13.15\n")
            (tools / "uv" / "uv").chmod(0o755)
            return Mock(returncode=0, stdout=b"", stderr=b"")
        with patch.object(et, "TOOLS", tools), patch.object(et, "find_uv",
                lambda: next((str(p) for p in (tools / "uv" / "uv",) if p.exists()), None)), \
                patch.object(et, "_uv_from_pypi", side_effect=et.SetupError("pypi down")), \
                patch.object(et, "_http", return_value=io.BytesIO(b"echo install")), \
                patch.object(et.subprocess, "run", side_effect=installer_ok) as run:
            self.assertEqual(et.get_uv(), str(tools / "uv" / "uv"))
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["UV_INSTALL_DIR"], str(tools / "uv"))     # stays inside .tools
            self.assertEqual(env["UV_NO_MODIFY_PATH"], "1")                # no shell files changed
        with patch.object(et, "TOOLS", self.root / "t2"), patch.object(et, "find_uv", return_value=None), \
                patch.object(et, "_uv_from_pypi", side_effect=et.SetupError("pypi down")), \
                patch.object(et, "_uv_from_installer", side_effect=OSError("no network")):
            with self.assertRaisesRegex(et.SetupError, "pypi down.*no network"):
                et.get_uv()

    def test_uv_cache_next_to_environments(self):
        et = launch.env_tools
        self.assertIn("UV_CACHE_DIR", os.environ)            # set (to .tools/uv-cache unless overridden)
        self.assertEqual(os.environ.get("UV_LINK_MODE"), "hardlink")

    def test_smoke_schedule(self):
        @contextmanager
        def claim(_):
            yield True
        seen = []
        with patch.object(launch, "claim", claim), patch.object(
                launch, "launch", lambda m, d, smoke=False, tasks=None: seen.append((m, d, smoke))):
            self.assertEqual(launch.schedule([launch.MODELS[0]], ["0"], smoke=True), 0)
        self.assertEqual(seen, [(launch.MODELS[0], "0", True)])


if __name__ == "__main__":
    unittest.main()