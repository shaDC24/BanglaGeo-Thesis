"""Adapter for lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct.

Qwen3-8B language backbone + OneVision-Encoder vision tower. Instruct model,
not a reasoning model -- but the Qwen3 chat template can emit an EMPTY
<think></think> pair, so that is stripped before the text reaches the scorer.

Follows the official model card:
- AutoModelForImageTextToText + AutoProcessor, both trust_remote_code=True
- transformers>=5.7.0, bf16
- chat template gets {"type": "image"} placeholders; the PIL images go to the
  processor separately:  processor(text=[prompt], images=[img], ...)

Text-only tasks (entailment / mcq / word_problem) send no image at all -- the
processor accepts images=None, so no blank-canvas confound here.

Override the checkpoint with  OV2_MODEL_ID=<hub id or local path>  if needed
(e.g. the mirror lmms-lab-ov2/LLaVA-OneVision2-8B-Instruct).
"""

import os
import re

import torch

from models import compat
from models.base import ModelAdapter

_EMPTY_THINK = re.compile(r"^\s*<think>\s*</think>\s*", re.DOTALL)


class LLaVAOneVision2_8B(ModelAdapter):
    MODEL_ID = os.environ.get(
        "OV2_MODEL_ID", "lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct"
    )
    QUANT_MODE = "4bit"          # --no_quant -> bf16 (~17 GB VRAM)
    IS_THINKING_MODEL = False
    MAX_NEW_TOKENS_BY_PROMPT = {
        "zero_shot": 64, "cot": 1024, "bangla": 1024,
        # visual_problem conditions declared explicitly (64 truncates diagrams)
        "diagram": 1024, "perception": 1024, "diagram_perception": 1024,
        "diagram_zs": 1024, "perception_zs": 1024, "diagram_perception_zs": 1024,
        "diagram_bangla": 1024, "perception_bangla": 1024,
        "diagram_perception_bangla": 1024,
    }
    REQUIRED_MODULES = ("torch", "transformers", "accelerate", "PIL")
    RECOMMENDED_MODULES = ("torchvision", "sentencepiece", "protobuf")

    def load_model(self):
        model = compat.load_vlm(
            ("AutoModelForImageTextToText",),
            self.MODEL_ID, torch.bfloat16, self.QUANT_MODE,
            trust_remote_code=True,
        )
        processor = compat.load_processor(self.MODEL_ID, trust_remote_code=True)
        return model, processor

    # ------------------------------------------------------------------
    @staticmethod
    def _template_messages(messages: list):
        """Copy of `messages` with PIL objects replaced by {"type": "image"}
        placeholders (what the chat template expects), plus the images in
        order."""
        clean, images = [], []
        for turn in messages:
            content = turn.get("content")
            if isinstance(content, str):
                clean.append({"role": turn["role"],
                              "content": [{"type": "text", "text": content}]})
                continue
            blocks = []
            for block in content or []:
                if block.get("type") == "image" and block.get("image") is not None:
                    images.append(block["image"].convert("RGB")
                                  if hasattr(block["image"], "convert")
                                  else block["image"])
                    blocks.append({"type": "image"})
                elif block.get("type") == "text":
                    blocks.append({"type": "text", "text": block.get("text", "")})
            clean.append({"role": turn["role"], "content": blocks})
        return clean, images

    @torch.inference_mode()
    def run_inference(self, model, processor, messages: list, max_new_tokens: int) -> str:
        chat, images = self._template_messages(messages)
        prompt = processor.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )

        proc_kwargs = {"text": [prompt], "return_tensors": "pt", "padding": True}
        if images:
            proc_kwargs["images"] = images
        inputs = processor(**proc_kwargs).to(model.device)

        # pixel tensors must match the model dtype (bf16), ids stay integer
        for key, val in inputs.items():
            if torch.is_tensor(val) and val.is_floating_point():
                inputs[key] = val.to(dtype=torch.bfloat16)

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None, top_k=None,
        )
        new_ids = generated_ids[0][prompt_len:]
        self.last_n_new_tokens = int(new_ids.shape[0])

        tokenizer = getattr(processor, "tokenizer", processor)
        text = compat.decode(tokenizer, new_ids, skip_special_tokens=True)
        return _EMPTY_THINK.sub("", text).strip()


ADAPTER = LLaVAOneVision2_8B()