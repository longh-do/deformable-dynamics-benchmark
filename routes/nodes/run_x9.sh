#!/bin/zsh
# Secondary variant "x9_s0" (labelled): the headline config trained on all nine other bear sessions
# (both modes) + the 76 toy sessions, seed 0, laptop GPU, three folds at a time (moved off Modal for
# budget, see PLAN.md). Starts after the bear-only runs finish.
cd "$(dirname "$0")"
while pgrep -f run_bearonly.sh > /dev/null; do sleep 30; done
ARGS=(${=$(cat pred_x1_args.txt)} --device mps --variant x9_s0 --seed 0)
run() { OMP_NUM_THREADS=2 .venv/bin/python -I s2_train.py --mode $1 --test $2 --train $3 "${ARGS[@]}" > pred/x9_$1_test$2.out 2>&1 }
others() { .venv/bin/python -c "print(','.join(str(e) for e in range(10) if e != $1))" }
for batch in "onearm 0;onearm 1;onearm 2" "onearm 3;onearm 4;twoarm 5" "twoarm 6;twoarm 7;twoarm 8" "twoarm 9"; do
  for job in ${(s:;:)batch}; do set -- ${=job}; run $1 $2 $(others $2) & done
  wait
done
echo done
