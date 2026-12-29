#!/usr/bin/env bash
# Qwen2.5-VL-32B-Instruct (4-bit) on word problems, answers 2501 to 4000 of 4000.
# Can run at the same time as run_qwen_wp.sh (even while it is running): it takes a free GPU, or a
# GPU with enough memory left. It saves to outputs/parts/ and merges into the word_problem output
# when it finishes (if run_qwen_wp.sh is still running then, run this again after it ends to merge).
#   bash run_qwen_wp_2501_4000.sh
#   progress: bash run.sh status qwen25vl_32b     stop: bash run.sh stop qwen25vl_32b
exec bash "$(dirname -- "$0")/run.sh" qwen25vl_32b --tasks word_problem --answers 2501-4000 "$@"
