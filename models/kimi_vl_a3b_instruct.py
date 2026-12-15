"""
Adapter for Kimi-VL-A3B-Instruct (moonshotai, Apr 2025; MoE 16B total / ~3B
active, MoonViT vision encoder, 128K context). The NON-thinking sibling of
Kimi-VL-A3B-Thinking-2506 -- chosen for the thesis extension because it answers
directly (much faster than the thinking model) and still takes images, so it
runs all four tasks including VisGeo. See PROBLEMS_AND_FIXES_LOG.md B25.

Same processor / remote modeling code / requirements as the thinking model, so
all loading and inference logic is inherited from models/kimi_vl_a3b_thinking.py.
Differences:
  * IS_THINKING_MODEL = False (no ◁think▷ block to split off)
  * token budgets = the paper's NON-thinking models (Gemma/Qwen/InternVL/
    DeepSeek-VL2): zero_shot 64, CoT-EN / CoT-BN 900. Visual *_zs prompts use
    the zero_shot budget, exactly like those models (common/runner.py fallback).
  * Moonshot recommends temperature 0.2 for Instruct; we use greedy decoding
    like every other model in the paper -- mention it in the paper.
Override the checkpoint with KIMI_INSTRUCT_MODEL_ID, or a local snapshot with
KIMI_MODEL_PATH.
"""

import os

from models.kimi_vl_a3b_thinking import KimiVLA3BThinking


class KimiVLA3BInstruct(KimiVLA3BThinking):
    MODEL_ID = os.environ.get("KIMI_INSTRUCT_MODEL_ID", "moonshotai/Kimi-VL-A3B-Instruct")
    IS_THINKING_MODEL = False
    MAX_NEW_TOKENS_BY_PROMPT = {"zero_shot": 64, "cot": 900, "bangla": 900}


ADAPTER = KimiVLA3BInstruct()
