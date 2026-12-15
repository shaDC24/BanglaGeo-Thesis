"""
Every model adapter implements this interface. common/runner.py only talks to
this interface, never to a specific model's API -- that is what lets 10 models
share one runner instead of 10 copies of the main loop.

An adapter file must define:

    MODEL_ID: str                     # HF hub id
    QUANT_MODE: "4bit" | "8bit" | None
    IS_THINKING_MODEL: bool           # wraps reasoning in <think>...</think>?
    MAX_NEW_TOKENS_BY_PROMPT: dict    # {"zero_shot": .., "cot": .., "bangla": ..}
    REQUIRED_MODULES: tuple           # hard requirement, checked before load (B3)
    RECOMMENDED_MODULES: tuple        # warn-only; may be needed per tf version

    def load_model() -> (model, processor)
    def run_inference(model, processor, messages, max_new_tokens) -> str
        # Must also set self.last_n_new_tokens to the number of tokens actually
        # generated, so the runner can tell a truncated generation apart from a
        # genuine parse failure (B15).
"""

from abc import ABC, abstractmethod


class ModelAdapter(ABC):
    MODEL_ID: str
    QUANT_MODE = "4bit"
    IS_THINKING_MODEL = False
    MAX_NEW_TOKENS_BY_PROMPT = {"zero_shot": 64, "cot": 900, "bangla": 900}
    # B3. Deliberately conservative: only list a module here if the model
    # genuinely cannot load without it. torchvision is REQUIRED for families
    # whose AutoProcessor builds a video sub-processor (Qwen2.5-VL, GLM-4.1V,
    # MiniCPM-V) but merely RECOMMENDED elsewhere -- Gemma3 completed a full
    # 300-inference run in a venv that had no torchvision at all, so making it
    # required would block a model that demonstrably works.
    # bitsandbytes/accelerate are added automatically when QUANT_MODE is set.
    REQUIRED_MODULES = ("torch", "transformers")
    RECOMMENDED_MODULES = ("torchvision", "sentencepiece", "protobuf")

    #: set by run_inference on every call
    last_n_new_tokens = None

    @abstractmethod
    def load_model(self):
        ...

    @abstractmethod
    def run_inference(self, model, processor, messages: list, max_new_tokens: int) -> str:
        ...