"""Adapter for google/gemma-3-12b-it. Gated model -- accept the license and
`huggingface-cli login` (or set HF_TOKEN) before running."""

import torch

from models import compat
from models.base import ModelAdapter


class Gemma3_12B(ModelAdapter):
    MODEL_ID = "google/gemma-3-12b-it"
    # 24GB GPU: bf16 leaves ~no headroom for KV-cache; 4bit (~7-8GB) is safe.
    # Override at runtime with --no_quant to skip bitsandbytes entirely.
    QUANT_MODE = "4bit"
    IS_THINKING_MODEL = False
    MAX_NEW_TOKENS_BY_PROMPT = {"zero_shot": 64, "cot": 900, "bangla": 900}
    # Gemma3 ran 300 inferences without torchvision, so it is NOT required.
    REQUIRED_MODULES = ("torch", "transformers", "huggingface_hub")
    RECOMMENDED_MODULES = ("torchvision", "sentencepiece", "protobuf")

    def load_model(self):
        model = compat.load_vlm(
            ("Gemma3ForConditionalGeneration", "AutoModelForImageTextToText"),
            self.MODEL_ID, torch.bfloat16, self.QUANT_MODE,
        )
        processor = compat.load_processor(self.MODEL_ID)
        return model, processor

    @torch.inference_mode()
    def run_inference(self, model, processor, messages: list, max_new_tokens: int) -> str:
        # tokenize=True + return_dict=True avoids the apply_chat_template ->
        # processor() round trip that can prepend a second BOS token (B20).
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(model.device)

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None,
        )
        new_ids = generated_ids[0][prompt_len:]
        self.last_n_new_tokens = int(new_ids.shape[0])
        return compat.decode(
            processor, new_ids,
            skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )


ADAPTER = Gemma3_12B()