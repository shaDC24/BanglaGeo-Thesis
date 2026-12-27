#!/usr/bin/env bash
# Qwen2.5-VL-32B-Instruct (4-bit) on word problems only.
# Can run at the same time as run_glm_wp.sh and the run_kimi_*.sh scripts: each takes its own free GPU.
#   bash run_qwen_wp.sh
#   progress: bash run.sh status qwen25vl_32b     stop: bash run.sh stop qwen25vl_32b
exec bash "$(dirname -- "$0")/run.sh" qwen25vl_32b --tasks word_problem "$@"
