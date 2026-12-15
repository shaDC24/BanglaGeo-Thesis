"""
Runtime dependency preflight.

Two tiers, because a blanket "everything needs torchvision" is wrong:

  REQUIRED     -- the model provably cannot load without it. Hard error.
  RECOMMENDED  -- may be needed depending on the installed transformers
                  version / checkpoint revision. Warning only, so a model that
                  works today is never blocked by a dependency it does not
                  actually use.

Evidence for the split:
  * Qwen2.5-VL and GLM-4.1V both raised
    "Qwen2VLVideoProcessor / Glm4vVideoProcessor requires the Torchvision
    library" from inside AutoProcessor.from_pretrained() -> REQUIRED.
  * Gemma3-12B completed a full 300-inference entailment run in a venv with no
    torchvision at all -> RECOMMENDED, not required.
"""

import importlib.util

# import name -> pip install name (they differ often enough to matter)
PIP_NAMES = {
    "qwen_vl_utils": "qwen-vl-utils",
    "PIL": "Pillow",
    "cv2": "opencv-python",
    "sklearn": "scikit-learn",
    "google.protobuf": "protobuf",
    "yaml": "PyYAML",
    "attrdict": "attrdict3",
    "deepseek_vl2": "--no-deps git+https://github.com/deepseek-ai/DeepSeek-VL2.git",
}

# Modules listed by their PIP name in an adapter, whose real IMPORT name
# differs. Without this, find_spec("protobuf") is always None even when
# protobuf is installed -- which is exactly the false-positive warning that
# appeared on every single run:
#     [warn] gemma3_12b: optional dependencies not installed: ['protobuf']
IMPORT_ALIASES = {
    "protobuf": "google.protobuf",
    "pillow": "PIL",
    "opencv-python": "cv2",
    "scikit-learn": "sklearn",
    "qwen-vl-utils": "qwen_vl_utils",
    "pyyaml": "yaml",
}


def import_name(module: str) -> str:
    return IMPORT_ALIASES.get(module.lower(), module)


def pip_name(module: str) -> str:
    if module in PIP_NAMES:
        return PIP_NAMES[module]
    for pip, imp in IMPORT_ALIASES.items():
        if imp == module:
            return pip
    return module


def _present(module: str) -> bool:
    """find_spec() raises (not returns None) for a dotted name whose PARENT
    package is absent, so guard it."""
    try:
        return importlib.util.find_spec(import_name(module)) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def missing(modules) -> list:
    return [m for m in modules if not _present(m)]


def check(adapter, model_name: str, strict: bool = True):
    """Returns the list of missing REQUIRED modules. Prints warnings for
    missing RECOMMENDED ones. Raises when strict and something required is
    absent."""
    required = list(getattr(adapter, "REQUIRED_MODULES", ()))
    recommended = list(getattr(adapter, "RECOMMENDED_MODULES", ()))

    # Quantized loading genuinely needs these, whatever the model family is.
    if getattr(adapter, "QUANT_MODE", None) in ("4bit", "8bit"):
        for module in ("bitsandbytes", "accelerate"):
            if module not in required:
                required.append(module)

    missing_required = missing(required)
    missing_recommended = [m for m in missing(recommended) if m not in missing_required]

    if missing_recommended:
        print(f"  [warn] {model_name}: optional dependencies not installed: "
              f"{missing_recommended}")
        print(f"         If loading fails with a 'requires the X library' error, run:")
        print(f"           pip install {' '.join(pip_name(m) for m in missing_recommended)}")

    if missing_required and strict:
        raise RuntimeError(
            f"[{model_name}] missing REQUIRED dependencies: {missing_required}\n"
            f"  Fix (fastest):\n"
            f"    source all_venv/venv_{model_name}/bin/activate\n"
            f"    pip install {' '.join(pip_name(m) for m in missing_required)}\n"
            f"    deactivate\n"
            f"  Fix (clean rebuild, picks up the updated requirements file):\n"
            f"    rm -rf all_venv/venv_{model_name}\n"
            f"    bash run.sh {model_name}      # rebuilds the environment, then resumes"
        )
    return missing_required


def report(adapter, model_name: str) -> dict:
    """Non-raising variant: report missing modules without stopping."""
    required = list(getattr(adapter, "REQUIRED_MODULES", ()))
    recommended = list(getattr(adapter, "RECOMMENDED_MODULES", ()))
    if getattr(adapter, "QUANT_MODE", None) in ("4bit", "8bit"):
        for module in ("bitsandbytes", "accelerate"):
            if module not in required:
                required.append(module)
    return {
        "model": model_name,
        "missing_required": missing(required),
        "missing_recommended": missing(recommended),
    }