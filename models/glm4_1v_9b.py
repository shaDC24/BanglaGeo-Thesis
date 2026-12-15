"""Adapter for THUDM/GLM-4.1V-9B-Thinking. A "thinking" model: it always wraps
reasoning in <think>...</think> before the final answer, so MAX_NEW_TOKENS is
large even for zero_shot. The split itself lives in
common/extraction.split_thinking(); this file just sets IS_THINKING_MODEL."""

import torch

from models import compat
from models.base import ModelAdapter


class GLM4_1V_9B(ModelAdapter):
    MODEL_ID = "THUDM/GLM-4.1V-9B-Thinking"
    QUANT_MODE = "4bit"
    IS_THINKING_MODEL = True
    MAX_NEW_TOKENS_BY_PROMPT = {"zero_shot": 1024, "cot": 2048, "bangla": 2048}
    # torchvision IS required: AutoProcessor builds Glm4vVideoProcessor.
    REQUIRED_MODULES = ("torch", "transformers", "torchvision")
    RECOMMENDED_MODULES = ("sentencepiece", "protobuf", "av")

    def load_model(self):
        model = compat.load_vlm(
            ("Glm4vForConditionalGeneration", "AutoModelForImageTextToText"),
            self.MODEL_ID, torch.bfloat16, self.QUANT_MODE,
        )
        # use_fast was removed in transformers v5 (fast is the default);
        # compat.call_tolerant drops it there and keeps it on 4.x.
        processor = compat.load_processor(self.MODEL_ID, use_fast=True)
        return model, processor

    @torch.inference_mode()
    def run_inference(self, model, processor, messages: list, max_new_tokens: int) -> str:
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(model.device)

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None,
        )
        new_ids = generated_ids[0][prompt_len:]
        self.last_n_new_tokens = int(new_ids.shape[0])
        # B21: skip_special_tokens=True can eat <think>/</think> if this
        # checkpoint registers them as special. Decode WITHOUT skipping first.
        text = compat.decode(processor, new_ids, skip_special_tokens=False)
        if "</think>" not in text:
            text = compat.decode(processor, new_ids, skip_special_tokens=True)
        else:
            for token in ("<|endoftext|>", "<|user|>", "<|assistant|>", "<|observation|>"):
                text = text.replace(token, "")
        return text.strip()


ADAPTER = GLM4_1V_9B()