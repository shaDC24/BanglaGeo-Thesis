# BanglaGeo: how to run the evaluation

This code evaluates vision-language models (VLMs) on Bangla geometry problems for the paper
**"Beyond the Diagram: Probing VLMs on Bangla Geometry"**.

Open-weight models run on your own GPU: the ten in `configs/experiments.txt` by default. Two
API models (GPT-6 and Gemini 3.1 Flash Lite) run through OpenRouter from any laptop. Every command below is
run from inside the repository folder (the folder that contains `run.sh`).

## Quick start

On a Linux machine with an NVIDIA GPU:

```bash
git clone https://github.com/shaDC24/BanglaGeo-Thesis.git   # 1. get the code
cd BanglaGeo-Thesis
cp .env.example .env && nano .env      # 2. put your Hugging Face token in .env: HF_TOKEN=hf_...
bash run.sh check                      # 3. check the machine and see what will run
bash run.sh smoke gemma3_12b           # 4. test on 1 item per task (optional, recommended)
bash run.sh all                        # 5. full run, in the background
```

Step 5 returns right away; the run keeps going after you log out. Follow it with
`bash run.sh status`. When it has finished, send back the `outputs/` folder.
The sections below explain each step.

---

## 1. What you need

* A Linux machine with an NVIDIA GPU (24 GB is enough; models run in 4-bit).
* An NVIDIA driver that supports CUDA 12.6 or newer.
* Disk space: about **25 GB** for the Python environments (the ten share one copy of PyTorch),
  plus the model weights if they are not downloaded yet (roughly 25–75 GB per model).
  `bash run.sh check` works out the numbers for your machine.
* Internet access to PyPI and Hugging Face.
* `screen`, which keeps the run going after you log out. Most servers have it; if not,
  install it with `sudo apt install screen`.
* A Hugging Face account and read token. On huggingface.co, accept the licences for
  **Gemma-3-12B** and **Llama-3.2-11B-Vision** with the same account. These two models are gated.

You do **not** need to install anything else yourself: no Python, `uv`, PyTorch or other
packages. The launcher fetches what is missing into `.tools/` and `all_venv/` inside the
repository folder, without admin rights and without changing anything outside it.

---

## 2. Set up (once)

```bash
git clone https://github.com/shaDC24/BanglaGeo-Thesis.git
cd BanglaGeo-Thesis
cp .env.example .env
```

If the repository is already cloned on the machine, get the latest code instead:

```bash
cd BanglaGeo-Thesis
git pull
```

Open `.env` and replace `hf_put_your_token_here` with your Hugging Face token:

```
HF_TOKEN=hf_xxxxxxxxxxxxxxxxx
```

Optional settings in `.env`:

* `HF_HOME=/big/disk/huggingface` stores model weights on a larger disk.
* `PYTHON=/usr/bin/python3.12` uses a specific Python 3.12.
* `BANGLAGEO_TORCH=cu128` forces a specific PyTorch build. The choices are `pypi`, `cu128` and `cu126`.
* `BANGLAGEO_GPU_MIN_FREE_GB=12` sets how much free GPU memory a model needs, for every model. The default is a per-model estimate (`MODEL_VRAM_GB` in `scripts/launch.py`); `0` turns the memory check off.
* `BANGLAGEO_MODELS_PER_GPU=2` limits how many models share one GPU (default 4).
* `BANGLAGEO_GPU_WAIT_MIN=30` is how long a model waits for GPU memory to be released before it starts loading.

Your token goes **only** in `.env`, which git ignores. Never put it in `.env.example`: that
file is committed, so the token would be published with the code.

---

## 3. Put the data in `data/`, and choose what runs

### The data

The repository already contains the evaluation data, so nothing needs to be added:

| File in `data/` | Task | Items |
| --- | --- | ---: |
| `entailment.csv` | Statement verification | 1000 |
| `word_problem.csv` | Word problems | 1000 |
| `mcq_original.csv` | MCQ, original option order | 1000 |
| `mcq_random.csv` | MCQ, shuffled option order | 1000 |
| `visual_problem.csv` | VisGeo diagram problems | 550 |
| `diagrams/` | Diagram images used by `visual_problem.csv` | |

All runs read the folder `data/`, which holds one CSV per task. A file belongs to a task when
its name **starts with the task name**:

| Task | File name starts with | Examples |
| --- | --- | --- |
| Statement verification | `entailment` | `entailment.csv`, `entailment_1000.csv` |
| Word problems | `word_problem` | `word_problem.csv`, `word_problem_1000.csv` |
| MCQ, original option order | `mcq_original` | `mcq_original_1000.csv` |
| MCQ, shuffled option order | `mcq_random` | `mcq_random_1000.csv` |
| VisGeo diagram problems | `visual_problem` | `visual_problem_550.csv` |

* **Every row of each file is used.** Files can have any number of rows, and different files
  can have different sizes.
* **Keep exactly one file per task** in `data/`. If there are two (say `word_problem_500.csv`
  and `word_problem_1000.csv`), the run stops and asks you to move one out.
* **A task without a file is skipped,** so you can add MCQ or VisGeo later.
* For VisGeo, put the diagram images in `data/` too (for example `data/diagrams/...`), matching
  the paths in the CSV's `Diagram_Image` column.
* Each file needs the usual columns. Entailment (statement verification) needs
  `number,Class,Type,statement,validity`. Word problems need
  `ID,Class,Type,Category,Problem_Text_BN,Answer`.
  MCQ also needs `option-A` to `option-D`.
* The same question must not appear twice in one file.

### Which models and tasks run: `configs/experiments.txt`

`bash run.sh all` runs the models listed in `configs/experiments.txt`, each with the tasks
on its line:

```
# model_name                task [task ...]
qwen25vl_32b                entailment  word_problem  mcq  visual_problem
gemma3_12b                  entailment  word_problem  mcq  visual_problem
# glm4_1v_9b                entailment  word_problem  mcq  visual_problem    <- skipped
pixtral_12b                 word_problem                                     <- only word problems
```

* Task names: `entailment`, `word_problem`, `mcq` (both option orders), `mcq_original`,
  `mcq_random`, `visual_problem`. A model name with no tasks means all tasks.
* To skip a model, put `#` at the start of its line. To skip a task for one model, delete it
  from that line.

### Choosing tasks on the command line

Add `--tasks` to any run command. It replaces the tasks in `experiments.txt` for that run:

```bash
bash run.sh all --tasks word_problem                 # every model, word problems only
bash run.sh all --tasks entailment mcq               # every model, two tasks
bash run.sh gemma3_12b --tasks word_problem          # one model, one task
bash run.sh smoke all --tasks word_problem           # quick test of those tasks only
bash run.sh check --tasks word_problem               # see what that run would do
```

**One slow model on two GPUs at once.** Start one command per task. Each takes its own free GPU
(no GPU number needed), and the two never run the same task twice:

```bash
bash run.sh kimi_vl_a3b_instruct --tasks entailment       # or: bash run_kimi_entailment.sh
bash run.sh kimi_vl_a3b_instruct --tasks word_problem     # or: bash run_kimi_wp.sh
```

**One task on two GPUs at once.** Split it by answer number with `--answers START-END` (both ends
included; item 1 with its 4 prompts is answers 1-4, item 2 is 5-8, and so on):

```bash
bash run.sh kimi_vl_a3b_instruct --tasks mcq_random --answers 1000-2500   # or: bash run_kimi_mcq_random_1000_2500.sh
bash run.sh kimi_vl_a3b_instruct --tasks mcq_random --answers 2501-4000   # or: bash run_kimi_mcq_random_2501_4000.sh
```

Each range is saved in `outputs/parts/` while it runs and is merged into the normal output file when
it finishes. A range can also start while a run of the whole task is already going (that run is not
stopped, and may do the same answers again). The range is then kept in `outputs/parts/` only, because
that run keeps rewriting the normal file: run the same range command again after it ends to merge.

With `--tasks`, the log is `logs/run_<model>+<task>.log`, for example
`logs/run_kimi_vl_a3b_instruct+entailment.log`. `bash run.sh status kimi_vl_a3b_instruct` shows
each command on its own line, and `bash run.sh stop kimi_vl_a3b_instruct` stops all of them.

### See what will run

`bash run.sh check` (next section) ends with a summary like this:

```
Data files in data/:
  visual_problem   visual_problem.csv                  550 items x 12 prompts
  mcq_original     mcq_original.csv                   1000 items x  4 prompts
  mcq_random       mcq_random.csv                     1000 items x  4 prompts
  entailment       entailment.csv                     1000 items x  4 prompts
  word_problem     word_problem.csv                   1000 items x  4 prompts

What each model runs:
  qwen25vl_32b                 visual_problem mcq_original mcq_random entailment word_problem   22600 answers
  gemma3_12b                   visual_problem mcq_original mcq_random entailment word_problem   22600 answers
```

---

## 4. Check the machine (1–2 minutes, nothing is installed)

```bash
bash run.sh check
```

This checks the driver, internet access, your token, your licence access for each model, free
disk space and the data in `data/`. It ends with `RESULT: ready` or a list of problems to fix first.

---

## 5. Quick test on 1 item (recommended)

The smoke test runs the **first item of each task** with every prompt, on the real GPU and model.
It confirms that the environment installs, the model loads and the answers can be read, in
minutes instead of hours.

```bash
bash run.sh smoke gemma3_12b                        # one model, 1 item per task
bash run.sh smoke all                               # every model in configs/experiments.txt
bash run.sh smoke gemma3_12b --tasks word_problem   # one model, 1 word problem only
```

Like the full run, this starts in the background (see the next section). When it has finished:

```bash
cat outputs/smoke/gemma3_12b_SMOKE.txt     # ends with RESULT: PASSED or RESULT: FAILED
ls outputs/smoke/model_raw_output/         # the model's answers, one CSV per task
```

The report also lists errors, empty, cut-off or unreadable answers, and the GPU memory used.
The test writes only to `outputs/smoke/`, so it never touches real results. The environment it
builds is reused by the full run.

To try a few items instead of one, put a small CSV (for example the first 5 rows) in `data/`
in place of the full file. There can be only one file per task in `data/`, so move the full
file out first.

---

## 6. Run the evaluation

All models in `configs/experiments.txt`, each with its tasks, with one command:

```bash
bash run.sh all
```

Or a single model:

| Model | Command |
| --- | --- |
| Qwen2.5-VL-32B | `bash run.sh qwen25vl_32b` |
| Gemma-3-12B | `bash run.sh gemma3_12b` |
| GLM-4.1V-9B-Thinking | `bash run.sh glm4_1v_9b` |
| InternVL3-8B | `bash run.sh internvl3_8b` |
| Llama-3.2-Vision-11B | `bash run.sh llama32_vision_11b` |
| MiniCPM-V-4.5 | `bash run.sh minicpmv4_5` |
| Phi-4-Reasoning-Vision-15B | `bash run.sh phi4_reasoning_vision_15b` |
| Pixtral-12B | `bash run.sh pixtral_12b` |
| LLaVA-OneVision-2-8B-Instruct | `bash run.sh llava_2_8b` |
| Kimi-VL-A3B-Instruct | `bash run.sh kimi_vl_a3b_instruct` |

A single model runs the tasks on its line in `configs/experiments.txt` (all tasks if its line is
commented out). Add `--tasks` to choose others, as in section 3.

For each model, the launcher does the following by itself:

1. It finds Python 3.12. If it is missing, it installs a private copy into `.tools/`
   without root access.
2. It picks the PyTorch build that matches your NVIDIA driver and tests it on the GPU.
3. It creates the model's own environment in `all_venv/venv_<model>`.
4. It downloads the model weights.
5. It runs every item of the chosen tasks in `data/` with every prompt, then computes the scores.

**GPUs.** The launcher looks at the **free memory** of every GPU with `nvidia-smi`. A GPU is
used when it has enough free memory for the model (about 10-14 GB for most models in 4-bit, 24 GB
for Qwen2.5-VL-32B; see `MODEL_VRAM_GB` in `scripts/launch.py`). Jobs of other users on the same GPU
do not matter, only the memory that is left. The GPU with the most free memory is used first, and a
GPU runs several models at the same time while their needs fit in its free memory. This also holds
across commands: a second `bash run.sh ...` can go on a GPU another BanglaGeo command is using, if
there is still room. Each run notes its need on its GPU (in `logs/launcher/`), and a new run counts
those notes as taken on top of the memory already in use, so a model that is still loading is never
overbooked. If no GPU has room, the run is not started: start it again later. It prints a table
showing the free memory of each GPU and which are skipped.

* Just before a model loads (after setup and download, which can take long), the launcher checks the
  memory again and waits (up to 30 minutes) if someone else has taken it, instead of failing with
  "Some modules are dispatched on the CPU or the disk".
* To change the memory a model needs, set `BANGLAGEO_GPU_MIN_FREE_GB=12` (for example) in `.env`.
* To choose the GPUs yourself, set `CUDA_VISIBLE_DEVICES` first, for example
  `CUDA_VISIBLE_DEVICES=2,3 bash run.sh all`. Then those GPUs are used as given, without the selection
  (the memory check right before loading still runs).
  SLURM GPU allocations are also used as given.

**It runs in the background.** A run takes many hours, so `bash run.sh` starts it inside a
`screen` session and returns right away. You can close the terminal or log out, and the run
keeps going. It prints something like this:

```
Started in the background, in screen session 'banglageo_all'.

  watch live : screen -r banglageo_all        (leave it running: Ctrl+A, then D)
  progress   : bash run.sh status
  output     : logs/screen_all.log
  stop       : bash run.sh stop all
```

* `screen -r banglageo_all` shows the run live. To leave it running, press **Ctrl+A**, release,
  then press **D**. Do not press Ctrl+C there: that stops the run.
* `screen -ls` lists the sessions, if you forget the name.
* When the run ends, its window stays open, so you can read the last lines. Close it with
  `screen -S banglageo_all -X quit`.
* To run in the current terminal instead, use `NO_SCREEN=1 bash run.sh all`. This also happens
  automatically inside `tmux` or `screen`, inside a SLURM batch job, or if `screen` is not installed.

---

## 7. Watch, stop and resume

Run these from any terminal, inside the repository folder:

```bash
bash run.sh status                  # progress of all models
bash run.sh status gemma3_12b       # one model
tail -f logs/run_gemma3_12b.log     # live log of one model
screen -r banglageo_all             # the launcher's own window (leave with Ctrl+A, then D)
bash run.sh stop gemma3_12b         # stop one model
bash run.sh stop all                # stop everything
```

**To resume, run the same command again.** If the old screen session is still open, close it
first (`screen -S banglageo_all -X quit`). Finished answers are kept, so the run continues
where it stopped. Progress is saved every 10 items. Failed or empty answers are retried
automatically.

**Changing the data after a run.** Each output file remembers the data file it was made from.

* **Adding a new task file** (for example the MCQ files) is fine. Run the same command again,
  and only the new task runs.
* **Changing a file that already has answers** is refused, so old and new items are never mixed.
  Move that task's output file out of `outputs/model_raw_output/` first, then run again.
* **Changing the prompts** (`common/prompts.py`) is also refused. Move all of the model's files
  out of `outputs/model_raw_output/` first, including `<model>_run.json`.

---

## 8. What is run, and where the results go

Each model answers every item under several prompt styles:

| Task | Prompts per item |
| --- | ---: |
| Statement verification (`entailment`) | 4 |
| Word problems (`word_problem`) | 4 |
| MCQ, original and shuffled option order (`mcq`) | 4 each |
| VisGeo diagram problems (`visual_problem`) | 12 |

Answers per model = items × prompts, added up over the files in `data/`. With the data in this
repository: 550 × 12 + 4 × 1000 × 4 = 22,600 answers per model.

The four text prompts are `zero_shot`, `cot` (English reasoning), `bangla` and
`bangla_reasoning` (explanation written in Bangla). VisGeo uses the same four styles with
three inputs: the diagram, a text description of it, or both. All decoding is greedy, so the
results are deterministic and one run is enough.

All results go into `outputs/`. **Send back the whole `outputs/` folder:**

| Folder | Contents |
| --- | --- |
| `outputs/model_raw_output/` | Every raw model answer, one CSV per model and task |
| `outputs/results/` | Scores per model and task |
| `outputs/human_evaluation/` | The Bangla-reasoning answers for human evaluation |

Logs are in `logs/run_<model>.log`. Everything the launcher printed in its screen window is also
in `logs/screen_<command>.log`, for example `logs/screen_all.log`.

---

## 9. API models: GPT-6 and Gemini 3.1 Flash Lite (no GPU)

These run from any computer through OpenRouter, on the same `data/` folder, and write to the
same `outputs/` folders.

```bash
pip install requests pandas numpy sympy Pillow
export OPENROUTER_API_KEY=...        # or put it in .env

python scripts/run_api_full.py --test                   # 3 items per task, shows the cost
python scripts/run_api_full.py                          # full run, both models
python scripts/run_api_full.py --models gemini31_flash_lite  # one model only
python scripts/run_api_full.py --status                 # progress and cost so far
```

* Add `--bangla_reasoning` to include the Bangla-explanation prompts. Use the same flag with `--status`.
* Add `--tasks entailment` (or any task names) to run only some tasks.
* Running the same command again resumes, and failed rows are retried.
* Cost per call is logged in `logs/api_usage_<model>_data_<task>.csv`.

---

## 10. Scores, and re-scoring stored answers (no model, no GPU)

Scoring happens during the run. When a task finishes, `outputs/results/<model>_<task>_metrics.csv`
gets one row per prompt with accuracy overall (`group_by` = `overall`), by topic (`topic`) and by
class level (`class`). The same table for only the Bangla-reasoning answers is in
`outputs/human_evaluation/metrics/`.

If the scoring code in `common/` changes, score the stored answers again without running any model:

```bash
python scripts/rescore_outputs.py
```

---

## 11. Folder guide

| Folder | What it is |
| --- | --- |
| `run.sh` | The one entry point for the GPU run |
| `data/` | **The dataset.** One CSV per task; its name starts with the task name |
| `outputs/` | All results, created by the run |
| `logs/` | Run logs, created by the run |
| `common/` | Prompts, the inference loop, answer extraction and scoring |
| `models/` | One adapter per model, plus `registry.py` |
| `configs/` | `experiments.txt`: which models run, and which tasks each runs |
| `requirements/` | Pinned packages for each model's environment |
| `scripts/` | The launcher (`launch.py`, `evaluate.py`), environment setup, API runner and helpers |
| `tests/` | Automated tests: `python3 -m unittest discover tests` and `python3 tests/test_scoring.py` |
| `model_raw_output/` | Raw model answers of the earlier 100-item run (kept for reference; not used by the current run) |
| `results/` | Scores of the earlier 100-item run (kept for reference; not used by the current run) |

---

## 12. Troubleshooting

* **The command stops before starting.** It prints what is missing: token, licence, disk space,
  driver or data. Fix that and run the same command again.
* **"WARN disk ... under the ~N GB for every model".** There is enough space to start, but maybe
  not for every model. The run continues; if the disk fills up, that model stops with an error.
  Free some space and run the same command again to continue.
* **"could not get uv".** The launcher downloads `uv` (the package installer) from pypi.org, or
  from astral.sh if that fails. Check that the machine can reach those sites.
* **"none of its tasks has a file in data/".** No CSV in `data/` starts with a name of the
  tasks chosen for that model. Check the file names, or the tasks in `configs/experiments.txt`.
* **"has 2 files for ...".** Two CSVs in `data/` start with the same task name. Keep one.
* **"has duplicate questions".** The same question appears twice in that CSV. Remove one copy.
* **"The data for ... changed since it was made".** See "Changing the data after a run" in section 7.
* **The run seems to have stopped right away.** Read `logs/screen_<command>.log` (for example
  `logs/screen_all.log`): the launcher's checks print what to fix there.
* **"A screen session ... already exists".** The earlier run is still going, or finished with its
  window open. Check with `bash run.sh status`. If it has finished, close it with the
  `screen -S ... -X quit` command shown, then start again.
* **Setup or the run fails.** Look at the end of `logs/run_<model>.log` for the error.
* **"no GPU has N GB of free memory".** No GPU has enough free memory for the models. Wait until
  memory is released, lower `BANGLAGEO_GPU_MIN_FREE_GB` in `.env`, or choose a GPU yourself with
  `CUDA_VISIBLE_DEVICES=<number> bash run.sh ...`.
* **"Some modules are dispatched on the CPU or the disk".** The model did not fit in the free
  memory of its GPU, usually because another job was using that GPU. Run it again: the launcher
  now picks a free GPU. If you chose the GPU with `CUDA_VISIBLE_DEVICES`, choose a free one.
* **"No free allocated GPU".** Another launcher job is already using the GPU. Check with
  `bash run.sh status`, or set `CUDA_VISIBLE_DEVICES`.
* **Do not** run two copies of the launcher on the same checkout.
* Some models load code from their Hugging Face repository (`trust_remote_code=True`).
  Use only the official model checkpoints.