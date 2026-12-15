"""Adapter for google/paligemma2-10b-mix-448.

READ THIS BEFORE INTERPRETING ANY PALIGEMMA NUMBERS
---------------------------------------------------
PaliGemma2 is NOT an instruction-tuned chat model. It has no chat template, it
uses a prefix-LM format, and the `-mix-` checkpoints are tuned for SHORT
image-grounded outputs: captions, few-token VQA answers, OCR, detection.

Three consequences, and one of them is an experimental confound you must
report:

1. NO CHAT TEMPLATE -- we send a flat prefix string, and PaliGemma's convention
   is that the prompt ends with "\\n" (the prefix/suffix separator).

2. AN IMAGE IS MANDATORY, not optional. PaliGemmaProcessor rejects a text-only
   call outright:
       ValueError: `images` are expected as arguments to a
                   `PaliGemmaProcessor` instance.
   The three current tasks are text-only, so there is no diagram to send. We
   therefore pass a BLANK WHITE 448x448 canvas.

   >>> CONFOUND: this model is conditioned on a blank image while the other
   >>> nine receive no image at all. That is not the same experimental
   >>> condition. Say so explicitly in the write-up. Once the visual_problem
   >>> pipeline exists and real diagrams are available, this goes away.

3. SHORT ANSWERS BY DESIGN. It will not produce chain-of-thought and will not
   follow an "Answer: True" contract -- it answers with a bare token like
   "true" or "4". common/extraction.py already accepts those through its
   last-line fallback, so no extractor change is needed. But it does mean the
   `cot` and `bangla` prompt types are measuring something this checkpoint
   structurally cannot do; interpret those separately from `zero_shot`.

4. IT NEEDS A TASK PREFIX. Measured on this exact setup:

       "answer en Is the sum of angles in a triangle 180 degrees? ..."
           -> "true"                                    (CORRECT)
       the same question inside our long unprefixed prompt
           -> "* Write the answer in the given space. ..."   (echoes instructions)

   So the model is NOT incapable of the task -- it answered a geometry T/F
   question correctly. It just needs its own input format. See TASK_PREFIX.

Including it is still worth doing -- "instruction-tuned VLMs handle Bangla
text-only geometry, caption-tuned ones do not" is a legitimate finding.

GATED REPO: accept the licence, then `huggingface-cli login`.
"""

import os

import torch

from models import compat
from models.base import ModelAdapter


class PaliGemma2_10B(ModelAdapter):
    MODEL_ID = "google/paligemma2-10b-mix-448"
    QUANT_MODE = "4bit"
    IS_THINKING_MODEL = False
    # Deliberately modest: this checkpoint does not produce long reasoning.
    MAX_NEW_TOKENS_BY_PROMPT = {"zero_shot": 64, "cot": 512, "bangla": 512}
    REQUIRED_MODULES = ("torch", "transformers", "huggingface_hub")
    # sentencepiece/protobuf are needed by the Gemma tokenizer on some builds.
    RECOMMENDED_MODULES = ("torchvision", "sentencepiece", "protobuf")

    #: the "-448" in the model id -- image side length this checkpoint expects
    IMAGE_SIZE = 448

    #: PaliGemma's task prefix. THIS IS FORMAT PARITY, NOT PROMPT ENGINEERING.
    #: Every other model gets processor.apply_chat_template(), which wraps the
    #: shared prompt in that model's own control tokens. PaliGemma has no chat
    #: template; its equivalent input-format wrapper is a task prefix.
    #: Omitting it is the same class of error as feeding a chat model a raw
    #: string with no role markers -- and it produced exactly that failure:
    #:
    #:   without prefix: "* Write the answer in the given space. * Do not
    #:                    include any information that is not mentioned..."
    #:                   (a CONTINUATION of the instruction, not an answer)
    #:   with prefix   : "true"     (correct, on a geometry T/F question)
    #:
    #: Set PALIGEMMA_TASK_PREFIX="" to disable and reproduce the failure.
    TASK_PREFIX = os.environ.get("PALIGEMMA_TASK_PREFIX", "answer en ")

    def load_model(self):
        model = compat.load_vlm(
            ("PaliGemmaForConditionalGeneration", "AutoModelForImageTextToText"),
            self.MODEL_ID, torch.bfloat16, self.QUANT_MODE,
        )
        processor = compat.load_processor(self.MODEL_ID)
        return model, processor

    @torch.inference_mode()
    def run_inference(self, model, processor, messages: list, max_new_tokens: int) -> str:
        # No chat template -- flatten to a plain prefix string. PaliGemma's
        # prefix-LM format expects the prompt to end with a newline.
        prompt = compat.messages_to_text(messages)
        if self.TASK_PREFIX and not prompt.startswith(self.TASK_PREFIX):
            prompt = self.TASK_PREFIX + prompt
        if not prompt.endswith("\n"):
            prompt += "\n"

        # An image is MANDATORY here (see the module docstring). Use the real
        # diagram when one is attached; otherwise a blank canvas so the
        # processor accepts the call at all.
        images = compat.messages_images(messages)
        if not images:
            images = [compat.blank_image(self.IMAGE_SIZE)]

        inputs = processor(
            text=prompt, images=images, return_tensors="pt"
        ).to(model.device)

        # input_ids includes the image soft tokens; slicing at its length is
        # still correct because generate() returns prompt + continuation.
        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None,
        )
        new_ids = generated_ids[0][prompt_len:]
        self.last_n_new_tokens = int(new_ids.shape[0])
        return compat.decode(processor, new_ids, skip_special_tokens=True).strip()


ADAPTER = PaliGemma2_10B()