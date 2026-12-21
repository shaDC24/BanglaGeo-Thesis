"""
Google Gemini 3.1 Flash Lite via OpenRouter (google/gemini-3.1-flash-lite).
Replaces Gemini 3.8 Flash (models/gemini38_flash.py) as the second API model.

Same setup as models/gpt_luna_6.py: API model, no GPU. All HTTP logic lives in
models/openrouter_base.py.

Setup:
    export OPENROUTER_API_KEY=sk-or-...    (or put it in CODE_BASE/.env;
                                            scripts/run_api_full.py loads it)

Optional environment overrides (defaults shown):
    GEMINI31_FLASH_LITE_REASONING_EFFORT=medium   # minimal | low | medium | high | off
    GEMINI31_FLASH_LITE_PROVIDER=auto             # e.g. "google-ai-studio"; auto = no pinning

Same reasoning effort, seed and token budgets as GPT-6 Luna, so the two API
models are run under the same conditions. Reasoning tokens count against
max_tokens; reasoning text (if returned) goes to the thinking_trace column.

Price note (OpenRouter, Dec 2026): about $0.25 / $1.50 per 1M input / output tokens.
"""

import os

from models.openrouter_base import OpenRouterAdapter

_EFFORT = os.environ.get("GEMINI31_FLASH_LITE_REASONING_EFFORT", "medium").strip().lower()
_PROVIDER = os.environ.get("GEMINI31_FLASH_LITE_PROVIDER", "auto").strip().lower()


class Gemini31FlashLite(OpenRouterAdapter):
    MODEL_ID = "google/gemini-3.1-flash-lite"
    IS_THINKING_MODEL = True

    REASONING = None if _EFFORT in ("", "off", "none") else {"effort": _EFFORT}
    PROVIDER_ORDER = () if _PROVIDER in ("", "auto") else tuple(
        p.strip() for p in _PROVIDER.split(",") if p.strip())
    ALLOW_PROVIDER_FALLBACKS = False

    MAX_NEW_TOKENS_BY_PROMPT = {
        # text tasks
        "zero_shot": 4096,
        "cot": 8192,
        "bangla": 8192,
        # visual_problem
        "diagram_zs": 4096,
        "perception_zs": 4096,
        "diagram_perception_zs": 4096,
        "diagram_bangla": 8192,
        "perception_bangla": 8192,
        "diagram_perception_bangla": 8192,
        "diagram": 8192,
        "perception": 8192,
        "diagram_perception": 8192,
        "diagram_bangla_reasoning": 8192,
    }


ADAPTER = Gemini31FlashLite()
