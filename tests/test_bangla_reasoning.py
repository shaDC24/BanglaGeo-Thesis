"""Offline checks for explicit Bangla explanations. No model, network or output files."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import prompts, runner
from scripts import run_api_full as api
from run_experiment import build_parser, build_tasks


class BanglaReasoningTests(unittest.TestCase):
    def test_text_answer_contracts(self):
        options = dict(A="প্রথম", B="দ্বিতীয়", C="তৃতীয়", D="চতুর্থ")
        for task, expected in (("mcq", "A/B/C/D"), ("entailment", "True/False"),
                               ("word_problem", "answer")):
            with self.subTest(task=task):
                text = prompts.build_prompt(task, "bangla_reasoning", "প্রশ্নটি", options)
                self.assertIn("প্রশ্নটি", text)
                self.assertIn("অবশ্যই বাংলায় লিখবে", text)
                self.assertIn("Reasoning: {step-by-step reasoning in Bangla}", text)
                self.assertTrue(text.endswith("Answer: {" + expected + "}"))
                if task == "mcq":
                    for k, v in options.items():
                        self.assertIn(f"{k}){v}", text)

    def test_visual_inputs(self):
        for base in ("diagram", "perception", "diagram_perception"):
            name = base + "_bangla_reasoning"
            with self.subTest(name=name):
                image = object() if name in runner._IMAGE_PROMPT_TYPES else None
                msg = prompts.build_messages("visual_problem", name, "প্রশ্নটি",
                                             image=image, perception="description-123")
                content = msg[0]["content"]
                text = content[-1]["text"]
                self.assertEqual(content[0]["type"] == "image", "diagram" in base)
                self.assertEqual("description-123" in text, "perception" in base)
                self.assertIn("অবশ্যই বাংলায় লিখবে", text)
                self.assertIn("শুধু শেষ উত্তরটি ইংরেজিতে দেবে", text)
                self.assertTrue(text.endswith("Answer: {answer}"))

    def test_default_and_explicit_selection(self):
        args = ["--model", "gemma3_12b", "--question_types", "entailment", "mcq",
                "word_problem", "visual_problem", "--mcq_variants", "original", "random"]
        tasks = build_tasks(build_parser().parse_args(args))
        self.assertEqual([len(t.prompt_types) for t in tasks], [4, 4, 4, 4, 12])
        bn = ["bangla_reasoning", *prompts.VISUAL_BANGLA_REASONING]
        tasks = build_tasks(build_parser().parse_args(args + ["--prompts", *bn]))
        self.assertEqual([len(t.prompt_types) for t in tasks], [1, 1, 1, 1, 3])
        adapter = SimpleNamespace(MAX_NEW_TOKENS_BY_PROMPT={"bangla": 1024, "zero_shot": 64})
        with contextlib.redirect_stdout(io.StringIO()):
            for name in bn:
                self.assertEqual(runner.resolve_max_new_tokens(adapter, "test", name),
                                 runner.BANGLA_REASONING_MIN_NEW_TOKENS)
            big = SimpleNamespace(MAX_NEW_TOKENS_BY_PROMPT={"bangla": 3072, "zero_shot": 64})
            for name in bn:
                self.assertEqual(runner.resolve_max_new_tokens(big, "test", name), 3072)
            own = SimpleNamespace(MAX_NEW_TOKENS_BY_PROMPT={"bangla": 900, "zero_shot": 64,
                                                            "bangla_reasoning": 1500})
            self.assertEqual(runner.resolve_max_new_tokens(own, "test", "bangla_reasoning"), 1500)

    def test_api_can_leave_it_out_and_does_not_duplicate_diagram(self):
        self.assertEqual(len(api.prompts_for("mcq_original", api.VIS9)), 3)
        self.assertEqual(len(api.prompts_for("visual_problem", api.VIS9)), 9)
        for task in api.TASKS:
            kind = "mcq" if task.startswith("mcq_") else task
            for vis in (api.VIS9, api.VIS9 + ["diagram_bangla_reasoning"]):
                self.assertCountEqual(api.prompts_for(task, vis, True),
                                      prompts.PROMPT_TYPES_BY_QUESTION_TYPE[kind])


if __name__ == "__main__":
    unittest.main()
