#!/bin/zsh
# Final stage-2 evaluation once all prediction files exist:
#   controls C2/C3 for every seed of the headline, then one results table over all variants.
cd "$(dirname "$0")"
for s in 0 1 2; do
  OMP_NUM_THREADS=4 .venv/bin/python -I s2_controls.py --variant x1_s$s > out/s2_controls_x1_s$s.log 2>&1
done
VECLIB_MAXIMUM_THREADS=4 .venv/bin/python -I s2_eval.py --variant x1_s0 --variant x1_s1 --variant x1_s2 \
  --variant x1_s0.swap --variant x1_s1.swap --variant x1_s2.swap --variant x9_s0 --variant b1 --variant floor_state > out/s2_eval_final.log 2>&1
echo done
