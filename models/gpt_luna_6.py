"""
OpenAI GPT-6 Luna via OpenRouter (openai/gpt-6-luna).

API model: no local weights, no GPU, no quantization. Runs from any laptop
with network access. All HTTP logic lives in models/openrouter_base.py.

Setup:
    export OPENROUTER_API_KEY=sk-or-...        # https://openrouter.ai/settings/keys

Optional environment overrides (defaults shown):
    GPT_LUNA_6_REASONING_EFFORT=medium   # minimal | low | medium | high | off
    GPT_LUNA_6_PROVIDER=openai           # comma list, e.g. "openai,azure"; "auto" = no pinning

Reasoning: GPT-6 Luna accepts OpenRouter's `reasoning` field. Reasoning
tokens count against max_tokens, so the budgets below are much larger than
the local models' (whose zero_shot budget is 64). Any reasoning text the API
returns is wrapped in <think>...</think> and lands in the thinking_trace
column (IS_THINKING_MODEL = True; keep registry.py in sync).

Determinism: the API does not expose greedy decoding. A fixed seed plus a
pinned provider is the closest equivalent -- state this in the paper.
"""

import os

from models.openrouter_base import OpenRouterAdapter

_EFFORT = os.environ.get("GPT_LUNA_6_REASONING_EFFORT", "medium").strip().lower()
_PROVIDER = os.environ.get("GPT_LUNA_6_PROVIDER", "openai").strip().lower()


class GptLuna6(OpenRouterAdapter):
    MODEL_ID = "openai/gpt-6-luna"
    IS_THINKING_MODEL = True

    REASONING = None if _EFFORT in ("", "off", "none") else {"effort": _EFFORT}
    PROVIDER_ORDER = () if _PROVIDER in ("", "auto") else tuple(
        p.strip() for p in _PROVIDER.split(",") if p.strip())
    # Same backend for every row; a 404 is better than silently mixing providers.
    ALLOW_PROVIDER_FALLBACKS = False

    # Budgets include hidden reasoning tokens. Output is $0.25-$1 per 1M
    # tokens, so generous caps are cheap; truncation would cost accuracy.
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


ADAPTER = GptLuna6()
