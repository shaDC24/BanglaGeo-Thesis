"""
Adapter for Kimi-VL-A3B-Thinking-2506 (moonshotai, MoE: 16B total / ~3B active,
MoonViT vision encoder + DeepSeek-V3-style language model, 128K context).
Written 2026-12-02 for the thesis extension -- see PROBLEMS_AND_FIXES_LOG.md B23.

Why the -2506 checkpoint: Moonshot marks the original Kimi-VL-A3B-Thinking as
deprecated and asks users to use 2506 ("thinks smarter while consuming fewer
tokens", higher resolution). Override with KIMI_MODEL_ID if you need the old one.

Notes
-----
* trust_remote_code model. Its own pinned stack (transformers 4.50.3, the
  version recorded in the checkpoint's config.json); does NOT use
  requirements/constraints.txt (same pattern as Phi-4 / DeepSeek-VL2).
* Thinking markers are ◁think▷ ... ◁/think▷ (NOT <think>). They are rewritten to
  <think> ... </think> here so common/extraction.split_thinking() separates the
  reasoning trace from the final answer, exactly as for GLM-4.1V / Phi-4.
* Greedy decoding (do_sample=False) like every model in the paper, although
  Moonshot recommends temperature 0.8 for this model -- report that deviation.
* Budget 3072 new tokens for every prompt type = the paper's budget for the
  other reasoning model (Phi-4-reasoning-vision). Truncated thoughts are
  reported by the runner as `truncated`.
* 4-bit NF4 for the language model; vision tower / projector / lm_head kept in
  bf16 via llm_int8_skip_modules (substring match -- harmless if a name differs).
* No flash-attn needed: the remote code guards the flash import and falls back
  to eager/sdpa attention.
"""

import os

import torch

from models import compat
from models.base import ModelAdapter

THINK_OPEN, THINK_CLOSE = "◁think▷", "◁/think▷"   # ◁think▷  ◁/think▷


class KimiVLA3BThinking(ModelAdapter):
    MODEL_ID = os.environ.get("KIMI_MODEL_ID", "moonshotai/Kimi-VL-A3B-Thinking-2506")
    QUANT_MODE = "4bit"
    IS_THINKING_MODEL = True
    MAX_NEW_TOKENS_BY_PROMPT = {"zero_shot": 3072, "cot": 3072, "bangla": 3072}
    REQUIRED_MODULES = ("torch", "transformers", "torchvision", "tiktoken", "PIL")
    RECOMMENDED_MODULES = ("blobfile",)

    def load_model(self):
        path = os.environ.get("KIMI_MODEL_PATH") or self.MODEL_ID
        from transformers import AutoModelForCausalLM
        quant = compat.build_quant_config(self.QUANT_MODE, torch.bfloat16)
        if quant is not None:
            quant.llm_int8_skip_modules = ["vision_tower", "multi_modal_projector", "lm_head"]
        kwargs = dict(
            trust_remote_code=True,
            quantization_config=quant,
            device_map={"": 0} if torch.cuda.is_available() else None,
            **compat.dtype_kwargs(torch.bfloat16),
        )
        model = compat.call_tolerant(AutoModelForCausalLM.from_pretrained, path, **kwargs)
        if quant is None and torch.cuda.is_available():
            model = model.cuda()
        model.eval()
        processor = compat.load_processor(path, trust_remote_code=True)
        return model, processor

    # ------------------------------------------------------------------
    @staticmethod
    def _images(messages):
        return compat.messages_images(messages)

    @staticmethod
    def _normalize_thinking(text: str) -> str:
        text = text.replace(THINK_OPEN, "<think>").replace(THINK_CLOSE, "</think>")
        # A truncated thought has an opening marker but no closing one; leave it
        # so split_thinking() keeps it out of the answer search when it can.
        return text.strip()

    @torch.inference_mode()
    def run_inference(self, model, processor, messages: list, max_new_tokens: int) -> str:
        images = self._images(messages)
        # The chat template only needs to know WHERE the image goes; the pixels
        # are passed to processor() separately (Moonshot's reference recipe).
        prompt = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(
            images=images if images else None, text=prompt, return_tensors="pt",
        )
        if images and "pixel_values" not in inputs:
            raise RuntimeError("Kimi-VL processor returned no pixel_values for a "
                               "diagram prompt -- refusing to run it text-only.")
        inputs = inputs.to(model.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

        prompt_len = inputs["input_ids"].shape[1]
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=False, temperature=None, top_p=None,
        )
        new_ids = out[0][prompt_len:]
        self.last_n_new_tokens = int(new_ids.shape[0])
        tok = getattr(processor, "tokenizer", processor)
        text = tok.decode(new_ids, skip_special_tokens=True,
                          clean_up_tokenization_spaces=False)
        return self._normalize_thinking(text)


ADAPTER = KimiVLA3BThinking()
