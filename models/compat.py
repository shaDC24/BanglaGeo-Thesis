"""
transformers 4.x / 5.x compatibility shim.

Why this exists
---------------
An unbounded `transformers>=4.50.0` in the requirements let pip resolve to
transformers 5.15.1, which renamed/removed several `from_pretrained` arguments
the adapters were passing:

    torch_dtype=          -> dtype=          (renamed in v5)
    low_cpu_mem_usage=    -> removed         (always on in v5)
    use_fast=             -> removed         (fast processors are the default)

Rather than hard-coding one version's spelling, this module does two things:

  1. Picks the right spelling from the installed major version.
  2. Wraps the call so that ANY still-unsupported keyword is detected from the
     TypeError, dropped with a printed note, and the call retried. That keeps
     the adapters working across the next rename too, instead of failing after
     a 4-minute model load.

Everything here is import-cheap: `transformers` is imported lazily inside the
functions so that `models/registry.py` stays torch-free for --rescore.
"""

import os
import re

_BAD_KWARG = re.compile(r"unexpected keyword argument ['\"](\w+)['\"]")


def transformers_version() -> str:
    """Never raises -- this is used inside error paths."""
    try:
        import transformers
    except ImportError:
        return "unknown"
    return getattr(transformers, "__version__", "unknown")


def transformers_major() -> int:
    """Defaults to 4 when the version cannot be determined -- the 4.x spelling
    is the one models/compat.py can recover from via call_tolerant()."""
    try:
        return int(str(transformers_version()).split(".")[0])
    except (ValueError, IndexError):
        return 4


def dtype_kwargs(dtype) -> dict:
    """`torch_dtype=` on transformers 4.x, `dtype=` on 5.x."""
    return {"dtype": dtype} if transformers_major() >= 5 else {"torch_dtype": dtype}


def loading_kwargs() -> dict:
    """`low_cpu_mem_usage` is a no-op that raises on 5.x."""
    return {} if transformers_major() >= 5 else {"low_cpu_mem_usage": True}


def call_tolerant(fn, *args, **kwargs):
    """Call `fn`, dropping any keyword it rejects, up to 8 times.

    Only TypeErrors that name a specific unexpected keyword are handled --
    anything else propagates untouched, so real bugs still surface."""
    kwargs = dict(kwargs)
    for _ in range(8):
        try:
            return fn(*args, **kwargs)
        except TypeError as exc:
            match = _BAD_KWARG.search(str(exc))
            if not match or match.group(1) not in kwargs:
                raise
            dropped = match.group(1)
            kwargs.pop(dropped)
            print(f"  [compat] transformers {transformers_version()} rejected "
                  f"'{dropped}=' -- retrying without it")
    return fn(*args, **kwargs)


def resolve_model_class(*names):
    """Return the first model class that exists in the installed transformers.

    v5 consolidated several `*ForConditionalGeneration` VLM classes; passing
    `AutoModelForImageTextToText` last gives a generic fallback that works for
    every vision-language checkpoint here.
    """
    import transformers
    tried = []
    for name in names:
        tried.append(name)
        cls = getattr(transformers, name, None)
        if cls is not None:
            return cls
    raise ImportError(
        f"None of {tried} exist in transformers {transformers_version()}. "
        f"Either pin transformers (see requirements/constraints.txt) or add "
        f"the new class name to this adapter's resolve_model_class() call."
    )


def build_quant_config(quant_mode, compute_dtype):
    """None when quantization is off -- which is also the --no_quant escape
    hatch, since it skips the bitsandbytes import entirely."""
    if quant_mode not in ("4bit", "8bit"):
        return None
    from transformers import BitsAndBytesConfig
    if quant_mode == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )


# ---------------------------------------------------------------------------
# Legacy trust_remote_code shim
# ---------------------------------------------------------------------------
# transformers v5 expects every PreTrainedModel to expose `all_tied_weights_keys`.
# It is set up by v5's own __init__/post_init path, so any model whose *remote*
# modeling code was written against transformers 4.x never gets it, and 4-bit
# loading dies inside the quantizer:
#
#   File transformers/quantizers/base.py, line 45, in get_keys_to_not_convert
#     if len(model.all_tied_weights_keys) > 0:
#   AttributeError: 'InternVLChatModel' object has no attribute
#                   'all_tied_weights_keys'. Did you mean: '_tied_weights_keys'?
#
# This affects EVERY trust_remote_code model pinned to a 4.x-era modeling file,
# not just InternVL3 -- expect MiniCPM-V and Phi-4 to hit the same wall.
#
# The shim installs a CLASS-LEVEL NON-DATA descriptor on PreTrainedModel.
# That specific mechanism matters:
#   * class attribute  -> found by normal lookup, so nn.Module.__getattr__
#                         (which raises) is never reached
#   * non-data (only __get__, no __set__) -> an instance attribute still WINS,
#                         so models that DO set it themselves are untouched
#   * a @property would be a DATA descriptor and would BLOCK transformers'
#     own assignment on every well-behaved model. Do not "simplify" this.

_TIED_KEYS_PATCHED = False


class _AllTiedWeightsKeysFallback:
    """Read-only fallback for `all_tied_weights_keys` on legacy remote code.

    MUST return a MAPPING, not a list. transformers v5 consumes this value in
    at least two different ways:

        quantizers/base.py:45          len(model.all_tied_weights_keys)
        integrations/accelerate.py:169 getattr(model, "all_tied_weights_keys", {}).keys()

    A list satisfies the first and fails the second with
    `'list' object has no attribute 'keys'`. The `{}` default in that getattr
    call is transformers telling us the expected shape.

    v5's format maps a tied parameter name to the source it is tied to:
        {"lm_head.weight": "model.embed_tokens.weight"}
    4.x-era remote code declares only the left-hand side, as a plain list, so
    the source names are not recoverable. Returning an EMPTY mapping is
    therefore the honest answer: the quantizer falls through to its own
    output-embedding detection instead of acting on a half-invented mapping.
    """

    def __get__(self, obj, objtype=None):
        # A FRESH dict every call -- transformers may mutate what it gets, and
        # a shared instance would leak state between models in one process.
        if obj is None:
            return {}
        legacy = getattr(obj, "_tied_weights_keys", None)
        if not legacy:
            return {}
        if isinstance(legacy, dict):
            return dict(legacy)
        if os.environ.get("THESIS_TIED_KEYS", "empty").lower() != "derive":
            return {}
        # THESIS_TIED_KEYS=derive: escape hatch only. Self-mapping is a guess
        # at the source names, so prefer the empty default unless you have a
        # concrete reason.
        return {key: key for key in legacy}


def patch_legacy_remote_code():
    """Idempotent. Applied automatically for trust_remote_code=True loads."""
    global _TIED_KEYS_PATCHED
    if _TIED_KEYS_PATCHED:
        return
    if transformers_major() < 5:
        _TIED_KEYS_PATCHED = True
        return
    try:
        from transformers import PreTrainedModel
    except ImportError:
        return
    if "all_tied_weights_keys" not in vars(PreTrainedModel):
        PreTrainedModel.all_tied_weights_keys = _AllTiedWeightsKeysFallback()
        print("  [compat] installed all_tied_weights_keys fallback for "
              "trust_remote_code models on transformers "
              f"{transformers_version()}")
    _TIED_KEYS_PATCHED = True


def load_vlm(model_names, model_id, dtype, quant_mode, **extra):
    """Standard load path shared by every adapter."""
    if extra.get("trust_remote_code"):
        patch_legacy_remote_code()
    model_cls = resolve_model_class(*model_names)
    kwargs = {
        "device_map": "auto",
        "quantization_config": build_quant_config(quant_mode, dtype),
        **dtype_kwargs(dtype),
        **loading_kwargs(),
        **extra,
    }
    model = call_tolerant(model_cls.from_pretrained, model_id, **kwargs)
    model.eval()
    return model


def load_processor(model_id, **extra):
    from transformers import AutoProcessor
    return call_tolerant(AutoProcessor.from_pretrained, model_id, **extra)


def decode(processor, ids, **extra):
    """`clean_up_tokenization_spaces` was removed from some v5 decoders."""
    return call_tolerant(processor.decode, ids, **extra)


# ---------------------------------------------------------------------------
# helpers for adapters that do NOT take a chat `messages` list
# ---------------------------------------------------------------------------
def messages_to_text(messages) -> str:
    """Flatten the standard messages list to plain prompt text.

    PaliGemma2 has no chat template, and InternVL3 / MiniCPM-V take the raw
    question string through their own `model.chat()` API, so all three need the
    text back out of the structure `common.prompts.build_messages()` produces.
    """
    parts = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
            continue
        for block in content or []:
            if block.get("type") == "text":
                parts.append(block["text"])
    return "\n".join(parts).strip()


def messages_images(messages) -> list:
    """Any PIL images carried in the messages (empty for the text-only tasks)."""
    images = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            continue
        for block in content or []:
            if block.get("type") == "image" and block.get("image") is not None:
                images.append(block["image"])
    return images


def load_tokenizer(model_id, **extra):
    """For adapters that use AutoTokenizer + a custom chat() API rather than
    AutoProcessor (InternVL3, MiniCPM-V)."""
    from transformers import AutoTokenizer
    return call_tolerant(AutoTokenizer.from_pretrained, model_id, **extra)


# ---------------------------------------------------------------------------
# Blank placeholder image for models that REQUIRE one
# ---------------------------------------------------------------------------
# Some vision-language processors refuse a text-only call outright:
#
#   ValueError: `images` are expected as arguments to a `PaliGemmaProcessor`
#               instance.
#
# For the text-only tasks (entailment / mcq / word_problem) there is no diagram
# to supply, so those models get a blank canvas. This is a real experimental
# confound and must be reported: the model is conditioning on a blank image,
# not on no image. Note it in the write-up for any model that uses this.
#
# Cached per size -- one allocation for a whole run, not one per prompt.
_BLANK_IMAGES = {}


def blank_image(size=448, color=(255, 255, 255)):
    """A plain white square, sized to the model's expected image resolution."""
    key = (size, color)
    if key not in _BLANK_IMAGES:
        from PIL import Image
        _BLANK_IMAGES[key] = Image.new("RGB", (size, size), color)
    return _BLANK_IMAGES[key]