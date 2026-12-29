#!/usr/bin/env bash
# Kimi-VL-A3B-Instruct on MCQ with shuffled options (mcq_random), answers 2501 to 4000 of 4000.
# Can run at the same time as run_kimi_mcq_random_1000_2500.sh: each takes its own free GPU.
#   bash run_kimi_mcq_random_2501_4000.sh
#   progress: bash run.sh status kimi_vl_a3b_instruct     stop: bash run.sh stop kimi_vl_a3b_instruct
exec bash "$(dirname -- "$0")/run.sh" kimi_vl_a3b_instruct --tasks mcq_random --answers 2501-4000 "$@"
