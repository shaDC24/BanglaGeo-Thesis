#!/usr/bin/env bash
# Kimi-VL-A3B-Instruct on MCQ with shuffled options (mcq_random), answers 3866 to 4000 of 4000.
# Runs next to the commands that are already going (nothing needs to be stopped): it takes a free
# GPU, or a GPU with enough memory left, and does the last part of the range that run_kimi_mcq_random_2501_4000.sh is working towards, so the
# two meet in the middle. Start both new scripts at once:
#   bash run_kimi_mcq_random_2371_2500.sh
#   bash run_kimi_mcq_random_3866_4000.sh
# It saves to outputs/parts/. While the whole-task run is still going, the answers stay there; run
# the range commands again after that run has ended to merge them into the mcq_random output.
#   progress: bash run.sh status kimi_vl_a3b_instruct     stop: bash run.sh stop kimi_vl_a3b_instruct
exec bash "$(dirname -- "$0")/run.sh" kimi_vl_a3b_instruct --tasks mcq_random --answers 3866-4000 "$@"
