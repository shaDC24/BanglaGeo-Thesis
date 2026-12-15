"""Adapter for Qwen/Qwen2.5-VL-32B-Instruct. Not a thinking model.
process_vision_info() returns (None, None) when messages carry no image block,
so this same path serves the text-only tasks today and visual_problem later.

PATCH (visual_problem zero-shot truncation):
The visual_problem "_zs" conditions (diagram_zs / perception_zs /
diagram_perception_zs) fell back to the plain "zero_shot" budget of 64 tokens
(see common/runner._PROMPT_BUDGET_FALLBACK). 64 tokens truncates this model
mid-reasoning before it ever emits an answer, so every zero-shot diagram row
scored ~0. Those three keys are now declared explicitly with a 900-token
budget, matching the cot/bangla visual conditions."""

import torch

from models import compat
from models.base import ModelAdapter


class Qwen25VL_32B(ModelAdapter):
    MODEL_ID = "Qwen/Qwen2.5-VL-32B-Instruct"
    QUANT_MODE = "4bit"
    IS_THINKING_MODEL = False
    MAX_NEW_TOKENS_BY_PROMPT = {
        "zero_shot": 64, "cot": 900, "bangla": 900,
        # visual_problem zero-shot conditions need the full budget, not 64.
        "diagram_zs": 900, "perception_zs": 900, "diagram_perception_zs": 900,
    }
    # torchvision IS required: Qwen2VLVideoProcessor is built eagerly inside
    # AutoProcessor.from_pretrained().
    REQUIRED_MODULES = ("torch", "transformers", "torchvision", "qwen_vl_utils")
    RECOMMENDED_MODULES = ("sentencepiece", "protobuf", "av")
    MAX_PIXELS_VISION = 768 * 28 * 28

    def load_model(self):
        model = compat.load_vlm(
            ("Qwen2_5_VLForConditionalGeneration", "AutoModelForImageTextToText"),
            self.MODEL_ID, torch.bfloat16, self.QUANT_MODE,
        )
        processor = compat.load_processor(
            self.MODEL_ID, min_pixels=256 * 28 * 28, max_pixels=self.MAX_PIXELS_VISION,
        )
        return model, processor

    @torch.inference_mode()
    def run_inference(self, model, processor, messages: list, max_new_tokens: int) -> str:
        from qwen_vl_utils import process_vision_info

        chat_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[chat_text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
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


ADAPTER = Qwen25VL_32B()