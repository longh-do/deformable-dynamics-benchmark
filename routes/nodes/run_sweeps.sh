#!/bin/zsh
# Stage 1 runs after the first main sweep (which used sigma = 1 x covering radius):
#  1. sensitivity: sigma 0.25 and the sigma 1 baseline at every 3rd frame (knn 8);
#  2. main curve again with the better weights (knn 8, sigma 0.5; picked on training sessions in every fold);
#  3. as-rigid-as-possible sweep (task 1.4) with the same weights, K = 64 and 128, every 2nd frame.
cd "$(dirname "$0")"
.venv/bin/python -I stage1.py --tag sens_knn8_s0.25 --K 16,64,128 --knn 8 --sigma 0.25 --every 3 > out/stage1_sens_knn8_s0.25.log 2>&1
.venv/bin/python -I stage1.py --tag sens_knn8_s1 --K 16,64,128 --knn 8 --sigma 1 --every 3 > out/stage1_sens_knn8_s1.log 2>&1
.venv/bin/python -I stage1.py --tag main_s05 --sigma 0.5 --save-states > out/stage1_main_s05.log 2>&1
for lam in 0 0.01 0.1 1 10 100; do
  .venv/bin/python -I stage1.py --tag arap${lam} --K 64,128 --variants rot --sigma 0.5 --arap $lam --every 2 --save-states > out/stage1_arap${lam}.log 2>&1
done
echo done
