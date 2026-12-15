"""Adapter for OpenGVLab/InternVL3-8B.

DIFFERENT ARCHITECTURE FROM EVERY OTHER ADAPTER HERE
----------------------------------------------------
InternVL3 does not expose an AutoProcessor + generate() path. It loads through
`AutoModel(trust_remote_code=True)` and is driven by a custom method:

    model.chat(tokenizer, pixel_values, question, generation_config)

so this adapter uses AutoTokenizer, sends the plain question string, and passes
pixel_values=None for the text-only tasks. That is the documented text-only
call for this family.

Because `.chat()` returns a decoded STRING rather than token ids, we cannot
count generated tokens exactly. `last_n_new_tokens` is estimated from the
tokenizer so that B15's truncation detection still works -- it flags a
generation as truncated only when the estimate reaches the budget, so a small
estimation error costs at most a mislabelled edge case, never a wrong score.

trust_remote_code=True runs code from the model repo. Pin the revision if you
need reproducibility.
"""

import torch

from models import compat
from models.base import ModelAdapter


class InternVL3_8B(ModelAdapter):
    MODEL_ID = "OpenGVLab/InternVL3-8B"
    QUANT_MODE = "4bit"
    IS_THINKING_MODEL = False
    MAX_NEW_TOKENS_BY_PROMPT = {"zero_shot": 64, "cot": 900, "bangla": 900}
    # torchvision/einops/timm are imported directly by the remote modeling code.
    REQUIRED_MODULES = ("torch", "transformers", "torchvision", "einops", "timm")
    RECOMMENDED_MODULES = ("sentencepiece", "protobuf")

    def load_model(self):
        model = compat.load_vlm(
            ("AutoModel",), self.MODEL_ID, torch.bfloat16, self.QUANT_MODE,
            trust_remote_code=True,
        )
        tokenizer = compat.load_tokenizer(
            self.MODEL_ID, trust_remote_code=True, use_fast=False
        )
        return model, tokenizer

    @torch.inference_mode()
    def run_inference(self, model, tokenizer, messages: list, max_new_tokens: int) -> str:
        question = compat.messages_to_text(messages)
        generation_config = dict(max_new_tokens=max_new_tokens, do_sample=False)

        response = model.chat(
            tokenizer, None, question, generation_config, history=None,
            return_history=False,
        )
        text = response[0] if isinstance(response, tuple) else response
        text = str(text)

        # .chat() returns a string, so estimate the token count for B15.
        try:
            self.last_n_new_tokens = len(tokenizer(text).input_ids)
        except Exception:                                       # noqa: BLE001
            self.last_n_new_tokens = None
        return text.strip()


ADAPTER = InternVL3_8B()