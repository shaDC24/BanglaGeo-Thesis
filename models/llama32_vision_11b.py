"""Adapter for meta-llama/Llama-3.2-11B-Vision-Instruct.

GATED REPO: accept the licence on the model page, then `huggingface-cli login`
or export HF_TOKEN. Failure presents as a 401/403 at load time, which
a dependency check cannot detect (nothing is missing from the venv).

Mllama's processor inserts a cross-attention image placeholder. For text-only
prompts we pass images=None, which is supported -- Llama-3.2-Vision degrades
gracefully to its text backbone.
"""

import torch

from models import compat
from models.base import ModelAdapter


class Llama32Vision11B(ModelAdapter):
    MODEL_ID = "meta-llama/Llama-3.2-11B-Vision-Instruct"
    QUANT_MODE = "4bit"
    IS_THINKING_MODEL = False
    MAX_NEW_TOKENS_BY_PROMPT = {"zero_shot": 64, "cot": 900, "bangla": 900}
    REQUIRED_MODULES = ("torch", "transformers", "huggingface_hub")
    RECOMMENDED_MODULES = ("torchvision", "sentencepiece", "protobuf")

    def load_model(self):
        model = compat.load_vlm(
            ("MllamaForConditionalGeneration", "AutoModelForImageTextToText"),
            self.MODEL_ID, torch.bfloat16, self.QUANT_MODE,
        )
        processor = compat.load_processor(self.MODEL_ID)
        return model, processor

    @torch.inference_mode()
    def run_inference(self, model, processor, messages: list, max_new_tokens: int) -> str:
        images = compat.messages_images(messages)
        chat_text = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = processor(
            images=images or None, text=chat_text, return_tensors="pt"
        ).to(model.device)

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None,
        )
        new_ids = generated_ids[0][prompt_len:]
        self.last_n_new_tokens = int(new_ids.shape[0])
        return compat.decode(processor, new_ids, skip_special_tokens=True)


ADAPTER = Llama32Vision11B()