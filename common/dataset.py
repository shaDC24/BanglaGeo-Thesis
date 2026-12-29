"""Which task files the data folder holds, and task-name handling.
Standard library only (the launcher imports it).

A CSV belongs to a task when its file name starts with the task name, e.g.
data/word_problem_1000.csv -> word_problem, data/mcq_random_1000.csv -> mcq_random.
Keep exactly one CSV per task in the folder."""
import csv
import os

# The tasks, in the order they are run and reported.
TASK_ORDER = ("visual_problem", "mcq_original", "mcq_random", "entailment", "word_problem")
# Names accepted in configs/experiments.txt and --tasks: every task, plus "mcq" for both orders.
TASK_GROUPS = {"mcq": ("mcq_original", "mcq_random")}
TASK_CHOICES = (*TASK_ORDER, *TASK_GROUPS)


def task_type(task):
    """mcq_original -> mcq; every other task name is its own question type."""
    return "mcq" if task.startswith("mcq_") else task


def expand_tasks(names):
    """['mcq', 'word_problem'] -> ['mcq_original', 'mcq_random', 'word_problem'] in TASK_ORDER."""
    chosen = set()
    for name in names:
        if name not in TASK_CHOICES:
            raise ValueError(f"unknown task {name!r}. Use: {' '.join(TASK_CHOICES)}")
        chosen.update(TASK_GROUPS.get(name, (name,)))
    return [t for t in TASK_ORDER if t in chosen]


def parse_answers(text):
    """'1000-2500' -> (1000, 2500): answer numbers, counted from 1, both ends included.
    Answers are numbered in run order: item 1 with every prompt, then item 2, and so on."""
    first, dash, last = text.partition("-")
    if not (dash and first.isdecimal() and last.isdecimal() and 1 <= int(first) <= int(last)):
        raise ValueError(f"bad answer range {text!r}. Use START-END, for example 1000-2500")
    return int(first), int(last)


def _belongs(file_name, task):
    stem = file_name[:-4]
    return stem == task or (stem.startswith(task) and stem[len(task)] in "_-.")


def find_task_files(data_dir):
    """Returns (present, missing): present = {task: csv path} for each task with a CSV in
    data_dir, missing = the tasks without one. Two CSVs for one task is an error."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"data folder {data_dir} not found")
    files = sorted(f for f in os.listdir(data_dir) if f.lower().endswith(".csv"))
    present, missing = {}, []
    for task in TASK_ORDER:
        matches = [f for f in files if _belongs(f, task)]
        if len(matches) > 1:
            raise ValueError(f"{data_dir} has {len(matches)} files for {task}: {', '.join(matches)}. "
                             f"Keep one, or move the others out of the folder.")
        if matches:
            present[task] = os.path.join(data_dir, matches[0])
        else:
            missing.append(task)
    return present, missing


def count_rows(csv_path):
    """Data rows in a CSV (header excluded), counting quoted multi-line cells once."""
    csv.field_size_limit(16 * 1024 * 1024)
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        return sum(1 for _ in csv.DictReader(f))
