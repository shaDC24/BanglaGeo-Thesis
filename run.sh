#!/usr/bin/env bash
# BanglaGeo GPU run. See README.md.
#
#   bash run.sh all                 models in configs/experiments.txt } start inside a detached
#   bash run.sh MODEL               one model                         } screen session, so the run
#   bash run.sh smoke MODEL|all     quick test                        } survives a closed terminal
#   bash run.sh check [MODEL] | status [MODEL] | stop MODEL|all      run here, in this terminal
#
#   Add --tasks to choose the tasks for this run instead of configs/experiments.txt:
#   bash run.sh all --tasks word_problem        (entailment word_problem mcq visual_problem)
#
#   Add --answers to run part of one task (answers are numbered item by item, prompt by prompt):
#   bash run.sh MODEL --tasks mcq_random --answers 1000-2500
#
#   NO_SCREEN=1 bash run.sh all     run in this terminal instead of a screen session
#
# No screen session is made inside screen or tmux, inside a SLURM batch job, without an
# interactive terminal, or when screen is not installed: the run then stays in this terminal.
set -euo pipefail
cd -- "$(dirname -- "$0")"
PY="${PYTHON:-python3}"
launch() { exec "$PY" -u scripts/launch.py "$@"; }

# Short commands, and anything argparse should answer directly.
case "${1:-}" in
    ""|-h|--help|check|status|stop) launch "$@" ;;
esac

# Catch a mistyped model or task name here, not inside a detached session where nobody sees it.
"$PY" scripts/launch.py "$@" --parse-only || exit 2

if [ "${NO_SCREEN:-0}" = 1 ] || [ -n "${STY:-}" ] || [ -n "${TMUX:-}" ] \
        || [ -n "${SLURM_JOB_ID:-}" ] || [ ! -t 0 ]; then
    launch "$@"
fi
if ! command -v screen >/dev/null 2>&1; then
    echo "screen is not installed, so the run starts in this terminal and stops if it closes."
    echo "To run it in the background instead, install screen (sudo apt install screen) and start again."
    echo
    launch "$@"
fi

words=(); for a in "$@"; do case "$a" in --tasks|--answers) ;; *) words+=("$a") ;; esac; done
session="banglageo_$(IFS=_; echo "${words[*]}")"
target="$1"; [ "$1" = smoke ] && target="$2"
sessions="$(screen -ls 2>/dev/null || true)"     # screen -ls exits 1 when sessions exist
if grep -q "[0-9]\.${session}[[:space:]]" <<< "$sessions"; then
    echo "A screen session '$session' already exists."
    echo "  watch it   : screen -r $session"
    echo "  progress   : bash run.sh status"
    echo "If it has finished, close it, then run this command again:"
    echo "  screen -S $session -X quit"
    exit 1
fi

mkdir -p logs
log="logs/screen_${session#banglageo_}.log"
inner="$(printf '%q ' "$PY" -u scripts/launch.py "$@")"
screen -dmS "$session" bash -c "set -o pipefail; $inner 2>&1 | tee -a $(printf '%q' "$log"); \
rc=\$?; echo; echo \"Finished (exit code \$rc). Type exit or press Ctrl+D to close this window.\"; exec bash"

echo "Started in the background, in screen session '$session'."
echo
echo "  watch live : screen -r $session        (leave it running: Ctrl+A, then D)"
echo "  progress   : bash run.sh status"
echo "  output     : $log"
echo "  stop       : bash run.sh stop $target"
echo
echo "You can close this terminal or log out; the run keeps going."
