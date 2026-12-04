#!/bin/zsh
# Secondary variant "b1" (bear only, labelled): the best bear-only development config by the selection
# rule (c4: graph network + grasp memory + grasp-falloff prior), all 10 folds, seed 0, laptop GPU.
# Three folds at a time.
cd "$(dirname "$0")"
ARGS=(--iters 1500 --batch 32 --arch gnn --grasp_mem --prior b2 --d 64 --layers 4 --dropout 0.1 --wd 0.01 --device mps --variant b1)
run() { OMP_NUM_THREADS=2 .venv/bin/python -I s2_train.py --mode $1 --test $2 "${ARGS[@]}" > pred/b1_$1_test$2.out 2>&1 }
mkdir -p pred
for batch in "onearm 0;onearm 1;onearm 2" "onearm 3;onearm 4;twoarm 5" "twoarm 6;twoarm 7;twoarm 8" "twoarm 9"; do
  for job in ${(s:;:)batch}; do run ${=job} & done
  wait
done
echo done
