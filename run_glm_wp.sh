#!/usr/bin/env bash
# GLM-4.1V-9B on word problems only.
# Can run at the same time as the run_kimi_*.sh scripts: each takes its own free GPU.
#   bash run_glm_wp.sh
#   progress: bash run.sh status glm4_1v_9b     stop: bash run.sh stop glm4_1v_9b
exec bash "$(dirname -- "$0")/run.sh" glm4_1v_9b --tasks word_problem "$@"
