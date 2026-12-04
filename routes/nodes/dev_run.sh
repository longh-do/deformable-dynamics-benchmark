#!/bin/zsh
# Run one stage-2 configuration on both leak-free development splits (see PLAN.md, task 2.2):
#   devA: train 0,1,2 -> validate 3 (one-arm; tunes the settings used for the TWO-arm folds)
#   devB: train 5,6,7 -> validate 8 (two-arm; tunes the settings used for the ONE-arm folds)
# Usage: ./dev_run.sh <name> [extra s2_train.py args...]
cd "$(dirname "$0")"
name=$1; shift
OMP_NUM_THREADS=2 .venv/bin/python -I s2_train.py --mode onearm --test 3 --train 0,1,2 --variant devA_$name --out_root dev --device mps "$@" > dev/devA_$name.out 2>&1 &
OMP_NUM_THREADS=2 .venv/bin/python -I s2_train.py --mode twoarm --test 8 --train 5,6,7 --variant devB_$name --out_root dev --device mps "$@" > dev/devB_$name.out 2>&1 &
wait
grep -h "test s" dev/devA_$name.out dev/devB_$name.out
