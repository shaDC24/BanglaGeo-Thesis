"""Adapter for microsoft/Phi-4-reasoning-vision-15B. A hybrid reasoning
model: it does NOT always wrap output in <think>...</think> -- it decides
THINK vs NOTHINK on its own, so the mode is forced by appending "<think>"
right after the chat template's generation prompt (Microsoft's documented
usage). The <think>/<nothink> split itself lives in
common/extraction.split_thinking().

Follows Microsoft's official huggingface-transformers/README.md:
- AutoModelForCausalLM, trust_remote_code=True, transformers>=4.57.1,<5.0.0
- prompt text via processor.tokenizer.apply_chat_template(..., tokenize=False)
- the image placeholder is a literal string put at the start of the user turn;
  text and images go to the processor separately:
      processor(text=prompt, images=[image], return_tensors="pt")
- fp16, 16,384-token context (~3,600 of it can be vision tokens).

BUG FIXED #1 (visual_problem diagram prompts all failed with
    AttributeError: 'Phi4VisionRProcessor' object has no attribute 'image_token'):
the old code read `processor.image_token`. The installed remote processor does
not expose that attribute, and only the diagram prompts ever touched the line,
which is why text-only / perception-only prompts ran fine. The placeholder is
now getattr(processor, "image_token", DEFAULT_IMAGE_TOKEN).

IMAGE INPUT FIX:
This model uses the literal `<image>` in its prompt. Its remote image
processor writes the dedicated -200 image marker to input_ids rather than
a conventional tokenizer special-token ID. Validate that marker and the
presence of image tensors before generating.

"""

import contextlib
import os

import torch

from models import compat
from models.base import ModelAdapter


@contextlib.contextmanager
def _allow_bnb_dtype_cast():
    """Suppress the bitsandbytes .to(dtype) guard during from_pretrained.

    modeling_phi4_visionr.py overrides from_pretrained and ends with
    `model.to(dtype)`; transformers' PreTrainedModel.to() raises
    "You cannot cast a bitsandbytes model in a new `dtype`" for a BNB model.
    The cast is a no-op here, so PreTrainedModel.to() is swapped for a shim
    ONLY during load_model() and restored unconditionally afterwards.
    """
    try:
        from transformers import PreTrainedModel
    except ImportError:
        yield
        return

    original_to = PreTrainedModel.to

    def _to_without_bnb_guard(self, *args, **kwargs):
        return torch.nn.Module.to(self, *args, **kwargs)

    PreTrainedModel.to = _to_without_bnb_guard
    try:
        yield
    finally:
        PreTrainedModel.to = original_to


class Phi4ReasoningVision15B(ModelAdapter):
    MODEL_ID = "microsoft/Phi-4-reasoning-vision-15B"
    QUANT_MODE = "4bit"
    IS_THINKING_MODEL = True
    MAX_NEW_TOKENS_BY_PROMPT = {"zero_shot": 3072, "cot": 3072, "bangla": 3072}
    REQUIRED_MODULES = ("torch", "transformers", "accelerate", "bitsandbytes", "einops")
    RECOMMENDED_MODULES = ("sentencepiece", "protobuf")

    #: The official Phi-4-reasoning-vision-15B processor expects `<image>`.
    DEFAULT_IMAGE_TOKEN = "<image>"

    def load_model(self):
        with _allow_bnb_dtype_cast():
            model = compat.load_vlm(
                ("AutoModelForCausalLM",),
                self.MODEL_ID, torch.float16, self.QUANT_MODE,
                trust_remote_code=True, attn_implementation="sdpa",
            )
        processor = compat.load_processor(self.MODEL_ID, trust_remote_code=True)
        return model, processor

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _split_text_and_image(messages: list):
        """Pull the plain-text instruction and (at most one) PIL image out of
        the framework's standard multimodal `messages` list
        ([{"role": "user", "content": [{"type": "image", "image": <PIL>},
        {"type": "text", "text": ...}]}], built by common/prompts.py)."""
        image = None
        text_parts = []
        for turn in messages:
            content = turn.get("content")
            if isinstance(content, str):
                text_parts.append(content)
                continue
            for block in content or []:
                if block.get("type") == "image":
                    image = block.get("image")
                elif block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
        return "\n".join(text_parts).strip(), image

    def _image_token(self, processor) -> str:
        override = os.environ.get("PHI4_IMAGE_TOKEN")
        if override:
            return override
        tok = getattr(processor, "image_token", None)   # absent on this processor
        return tok if isinstance(tok, str) and tok else self.DEFAULT_IMAGE_TOKEN

    @staticmethod
    def _has_pixels(inputs) -> bool:
        return any(
            ("pixel" in k.lower() or "image" in k.lower())
            and hasattr(v, "numel") and v.numel() > 0
            for k, v in inputs.items() if k != "input_ids"
        )

    @staticmethod
    def _placeholder_expanded(processor, token: str, inputs) -> bool:
        """Verify the Phi-4 processor inserted its numerical image marker.

        This processor uses IMAGE_TOKEN_INDEX = -200, which is not a
        tokenizer vocabulary ID. Therefore convert_tokens_to_ids() is not
        suitable for validating the image placeholder.
        """
        ids = inputs.get("input_ids")
        if ids is None:
            return False
        if not torch.is_tensor(ids):
            ids = torch.as_tensor(ids)
        return bool((ids == -200).any().item())

    @staticmethod
    def _to_model(inputs, model) -> dict:
        """Move to the model's device and cast floating tensors (pixel values)
        to the model dtype."""
        dtype = getattr(model, "dtype", None)
        cast = dtype is not None and getattr(dtype, "is_floating_point", True)
        out = {}
        for key, val in inputs.items():
            if torch.is_tensor(val):
                if cast and val.is_floating_point():
                    out[key] = val.to(model.device, dtype=dtype)
                else:
                    out[key] = val.to(model.device)
            else:
                out[key] = val
        return out

    def _build_prompt(self, processor, content: str) -> str:
        prompt = processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True,
        )
        # Force the reasoning mode -- otherwise this model decides THINK vs
        # NOTHINK on its own, which would make MAX_NEW_TOKENS and the
        # think/nothink comparison across prompt_types inconsistent.
        return prompt + ("<think>" if self.IS_THINKING_MODEL else "<nothink>")

    def _build_inputs(self, processor, model, instruction, image):
        if image is None:
            inputs = processor(text=self._build_prompt(processor, instruction),
                               images=None, return_tensors="pt")
            return self._to_model(inputs, model)

        token = self._image_token(processor)
        inputs = processor(
            text=self._build_prompt(processor, f"{token}\n{instruction}"),
            images=[image], return_tensors="pt",
        )
        # Never silently run a diagram prompt as text-only: require BOTH that
        # pixel tensors exist AND that the placeholder expanded into input_ids.
        if not self._has_pixels(inputs):
            raise RuntimeError(
                f"Phi-4 processor produced no image tensors "
                f"(keys={list(inputs.keys())}) with placeholder {token!r}. "
                f"Expected a real PIL image and the literal <image> placeholder."
            )
        if not self._placeholder_expanded(processor, token, inputs):
            raise RuntimeError(
                f"Phi-4 image placeholder {token!r} did not produce the -200 "
                f"image marker in input_ids. Use <image> and verify the "
                f"model-specific processor version."
            )
        return self._to_model(inputs, model)

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def run_inference(self, model, processor, messages: list, max_new_tokens: int) -> str:
        instruction, image = self._split_text_and_image(messages)
        inputs = self._build_inputs(processor, model, instruction, image)

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            eos_token_id=processor.tokenizer.eos_token_id, do_sample=False,
        )
        new_ids = generated_ids[0][prompt_len:]
        self.last_n_new_tokens = int(new_ids.shape[0])
        text = compat.decode(processor, new_ids, skip_special_tokens=True)

        # The mode token was forced via the prompt, so it isn't echoed back --
        # re-attach it so split_thinking() downstream finds <think>...</think>.
        if self.IS_THINKING_MODEL and not text.lstrip().startswith("<think>"):
            text = "<think>" + text
        return text.strip()


ADAPTER = Phi4ReasoningVision15B()
