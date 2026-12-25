#!/usr/bin/env bash
# Kimi-VL-A3B-Instruct on statement verification (entailment) only.
# Can run at the same time as run_kimi_wp.sh: each takes its own free GPU.
#   bash run_kimi_entailment.sh
#   progress: bash run.sh status kimi_vl_a3b_instruct     stop: bash run.sh stop kimi_vl_a3b_instruct
exec bash "$(dirname -- "$0")/run.sh" kimi_vl_a3b_instruct --tasks entailment "$@"
