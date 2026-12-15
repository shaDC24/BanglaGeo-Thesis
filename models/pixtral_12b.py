"""Adapter for Pixtral-12B.

MODEL ID WARNING
----------------
`mistralai/Pixtral-12B-2409` is the original Mistral-format checkpoint and is
not directly loadable through transformers' `from_pretrained()` path used in
this repo. The transformers-compatible conversion is
`mistral-community/pixtral-12b`, which is what this adapter targets.

The pasted reference script also used the community conversion plus
`LlavaForConditionalGeneration` / `AutoProcessor`, so this adapter mirrors that
load path while fitting the shared `ModelAdapter` contract.
"""

import torch
from PIL import Image

from models import compat
from models.base import ModelAdapter


def _resize_if_needed(image: Image.Image, max_side: int = 1024) -> Image.Image:
    """Keep large images from exploding the vision token count."""
    if image is None:
        return image
    image = image.convert("RGB")
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image
    scale = max_side / longest
    new_size = (int(width * scale), int(height * scale))
    return image.resize(new_size, Image.LANCZOS)


class Pixtral12B(ModelAdapter):
    MODEL_ID = "mistral-community/pixtral-12b"
    # The pasted script defaulted to 4-bit to fit 24GB-class GPUs.
    QUANT_MODE = "4bit"
    IS_THINKING_MODEL = False
    # Pixtral's context window is much larger than the smaller LLaVA-family
    # models in this repo, so we can afford a roomier generation budget.
    MAX_NEW_TOKENS_BY_PROMPT = {"zero_shot": 64, "cot": 2048, "bangla": 2048}
    REQUIRED_MODULES = ("torch", "transformers")
    RECOMMENDED_MODULES = ("torchvision", "sentencepiece", "protobuf", "PIL")

    def load_model(self):
        model = compat.load_vlm(
            ("LlavaForConditionalGeneration", "AutoModelForImageTextToText"),
            self.MODEL_ID,
            torch.float16,
            self.QUANT_MODE,
            attn_implementation="sdpa",
        )
        processor = compat.load_processor(self.MODEL_ID)
        return model, processor

    @torch.inference_mode()
    def run_inference(self, model, processor, messages: list, max_new_tokens: int) -> str:
        images = [_resize_if_needed(img) for img in compat.messages_images(messages)]
        chat_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=chat_text,
            images=images or None,
            return_tensors="pt",
        ).to(model.device)

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            eos_token_id=processor.tokenizer.eos_token_id,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
        new_ids = generated_ids[0][prompt_len:]
        self.last_n_new_tokens = int(new_ids.shape[0])
        return compat.decode(
            processor,
            new_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()


ADAPTER = Pixtral12B()
