"""Adapter for openbmb/MiniCPM-V-4_5.

Matches the user's standalone script:
  - load via AutoModel(..., trust_remote_code=True)
  - run inference through model.chat(...)
  - default to 4-bit, like every other local model (MINICPM_QUANT_MODE=none for bf16)
  - default to fast mode (enable_thinking=False)

Environment overrides
---------------------
    MINICPM_ENABLE_THINKING=1   enable <think> reasoning mode
    MINICPM_QUANT_MODE=4bit     default; or 8bit / none (bf16)

trust_remote_code=True runs code downloaded from the model repo.
"""

import os

import torch

from models import compat
from models.base import ModelAdapter

MAX_IMAGE_SIDE = 1344


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_quant_mode() -> str | None:
    value = (os.environ.get("MINICPM_QUANT_MODE") or "4bit").strip().lower()
    if value in {"none", "bf16"}:
        return None
    if value in {"4bit", "8bit"}:
        return value
    raise ValueError(
        "MINICPM_QUANT_MODE must be one of: 4bit, 8bit, none, bf16"
    )


def _resize_image(image):
    width, height = image.size
    longest = max(width, height)
    if longest <= MAX_IMAGE_SIDE:
        return image
    scale = MAX_IMAGE_SIDE / longest
    new_size = (int(width * scale), int(height * scale))
    from PIL import Image

    return image.resize(new_size, Image.LANCZOS)


class MiniCPMV4_5(ModelAdapter):
    MODEL_ID = "openbmb/MiniCPM-V-4_5"
    QUANT_MODE = _env_quant_mode()
    ENABLE_THINKING = _env_flag("MINICPM_ENABLE_THINKING", default=False)
    IS_THINKING_MODEL = ENABLE_THINKING
    MAX_NEW_TOKENS_BY_PROMPT = {"zero_shot": 1024, "cot": 1024, "bangla": 1024}
    REQUIRED_MODULES = ("torch", "transformers", "torchvision")
    RECOMMENDED_MODULES = ("sentencepiece", "protobuf", "PIL")

    def load_model(self):
        from transformers import AutoModel

        compat.patch_legacy_remote_code()
        quant_config = compat.build_quant_config(self.QUANT_MODE, torch.bfloat16)

        kwargs = {
            "trust_remote_code": True,
            "attn_implementation": "sdpa",
            **compat.dtype_kwargs(torch.bfloat16),
        }

        if quant_config is not None:
            kwargs["device_map"] = "auto"
            kwargs["quantization_config"] = quant_config

        model = compat.call_tolerant(AutoModel.from_pretrained, self.MODEL_ID, **kwargs)
        if quant_config is None and torch.cuda.is_available():
            model = model.to(device="cuda")
        model.eval()

        tokenizer = compat.load_tokenizer(self.MODEL_ID, trust_remote_code=True)
        return model, tokenizer

    @torch.inference_mode()
    def run_inference(self, model, tokenizer, messages: list, max_new_tokens: int) -> str:
        prompt = compat.messages_to_text(messages)
        images = [_resize_image(image) for image in compat.messages_images(messages)]
        content = [*images, prompt] if images else [prompt]
        msgs = [{"role": "user", "content": content}]

        response = compat.call_tolerant(
            model.chat,
            msgs=msgs,
            tokenizer=tokenizer,
            enable_thinking=self.ENABLE_THINKING,
            max_new_tokens=max_new_tokens,
            sampling=False,
        )
        text = response[0] if isinstance(response, tuple) else response
        text = str(text).strip()

        try:
            self.last_n_new_tokens = len(tokenizer(text).input_ids)
        except Exception:                                   # noqa: BLE001
            self.last_n_new_tokens = None
        return text


ADAPTER = MiniCPMV4_5()
