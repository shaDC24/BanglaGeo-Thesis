"""
Central model registry -- the thesis roster (local VLMs + OpenRouter API models).

Adding a model = write one file in models/ following base.ModelAdapter, then
add ONE line to MODEL_SPECS.

Imports are LAZY: `import models.registry` must not pull in torch or
transformers, so offline tooling (--rescore, --dry_run, the scoring regression
tests) works in a plain venv with no GPU stack.
"""

import importlib

# name -> (module path, is_thinking_model)
# is_thinking_model is duplicated here so metadata is available without
# importing the adapter (and therefore torch).
MODEL_SPECS = {
    # All models stay registered: this dict only defines what --model accepts.
    # Choose what RUNS in configs/experiments*.txt -- never comment models out
    # here (that made every other batch line fail with "invalid choice", log B1;
    # it happened again before the 500-sample run, log B29).
    "gemma3_12b":                ("models.gemma3_12b",                False),
    "glm4_1v_9b":                ("models.glm4_1v_9b",                True),
    "qwen25vl_32b":              ("models.qwen25vl_32b",              False),
    # --- standard AutoProcessor + generate() ---
    "llava_2_8b":                ("models.llava_2_8b",                False),
    "llama32_vision_11b":        ("models.llama32_vision_11b",        False),
    "paligemma2_10b":            ("models.paligemma2_10b",            False),
    "pixtral_12b":               ("models.pixtral_12b",               False),
    "phi4_reasoning_vision_15b": ("models.phi4_reasoning_vision_15b", True),
    # --- thesis extension (2026-12) -- own venv, transformers 4.38.2 ---
    "deepseek_vl2":              ("models.deepseek_vl2",              False),
    "deepseek_vl2_small":        ("models.deepseek_vl2_small",        False),
    "kimi_vl_a3b_thinking":      ("models.kimi_vl_a3b_thinking",      True),
    "kimi_vl_a3b_instruct":      ("models.kimi_vl_a3b_instruct",      False),
    # --- custom model.chat() API, trust_remote_code=True ---
    "internvl3_8b":              ("models.internvl3_8b",              False),
    "minicpmv4_5":               ("models.minicpmv4_5",               True),
    # --- API models via OpenRouter (no GPU; see models/openrouter_base.py) ---
    "gpt_luna_6":                ("models.gpt_luna_6",                True),
    "gemini38_flash":            ("models.gemini38_flash",            True),
    "gemini31_flash_lite":       ("models.gemini31_flash_lite",       True),
}

MODEL_REGISTRY = MODEL_SPECS   # backwards-compatible name for --model choices

# Models whose repo is gated: accept the licence on the model page and run
# `huggingface-cli login` (or export HF_TOKEN) first. A missing token presents
# as a 401/403 at load time -- a dependency check cannot detect it, because
# nothing is missing from the venv.
GATED_MODELS = {
    "gemma3_12b", "paligemma2_10b", "llama32_vision_11b",
}

# Models that execute code downloaded from the model repo.
TRUST_REMOTE_CODE_MODELS = {
    "internvl3_8b", "minicpmv4_5", "phi4_reasoning_vision_15b",
    "deepseek_vl2", "deepseek_vl2_small", "kimi_vl_a3b_thinking",
    "kimi_vl_a3b_instruct",
}


class _AdapterMeta:
    """Metadata-only stand-in used by --rescore. Carries just enough for the
    scoring path (<think> splitting); raises if anyone runs inference."""

    def __init__(self, name, is_thinking):
        self.MODEL_ID = f"<meta:{name}>"
        self.QUANT_MODE = None
        self.IS_THINKING_MODEL = is_thinking
        self.REQUIRED_MODULES = ()
        self.RECOMMENDED_MODULES = ()

    def load_model(self):
        raise RuntimeError("metadata-only adapter: cannot run inference")

    def run_inference(self, *args, **kwargs):
        raise RuntimeError("metadata-only adapter: cannot run inference")


def _check(name):
    if name not in MODEL_SPECS:
        raise ValueError(
            f"Unknown model '{name}'. Registered models: {sorted(MODEL_SPECS)}"
        )


def get_adapter(name: str):
    _check(name)
    module_path, _ = MODEL_SPECS[name]
    return importlib.import_module(module_path).ADAPTER


def get_adapter_meta(name: str):
    _check(name)
    _, is_thinking = MODEL_SPECS[name]
    return _AdapterMeta(name, is_thinking)