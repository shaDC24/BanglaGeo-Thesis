#!/usr/bin/env bash
# Runs INSIDE the activated venv, after requirements_<model>.txt.
# --no-deps: upstream pyproject pins torch==2.0.1 / transformers==4.38.2 and
# would try to downgrade torch. Our requirements file already provides the deps.
# To make runs exactly reproducible, replace @main with a commit hash once the
# first smoke test passes, and record it in PROBLEMS_AND_FIXES_LOG.md.
set -euo pipefail
pip install -q --no-deps "git+https://github.com/deepseek-ai/DeepSeek-VL2.git@main"
python - <<'PY'
import importlib, sys
for m in ("deepseek_vl2.models", "attrdict", "timm", "einops"):
    importlib.import_module(m)
import transformers
print("deepseek_vl2 import OK; transformers", transformers.__version__, "python", sys.version.split()[0])
PY
