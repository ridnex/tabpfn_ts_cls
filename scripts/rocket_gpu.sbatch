#!/bin/bash
#SBATCH --job-name=rocket-g1-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# RocketPFN no-norm, 1 group (1000 kernels), GPU features (aeon's kernels, identical numbers), A100, with static.
# 1) feature time CPU vs GPU + identical check, P12 / P19 / PN12 -> results/time_rocket.csv
# 2) accuracy + total time, 5 splits, tag rocketpfn_nonorm_g1_gpu_a100 -> results/raindrop_*.csv
# 3) stage profile split 1 (feat / prep / S1 / S2 / S3 / dec / others) -> results/profile_stages.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
"$PY" scripts/time_rocket.py --datasets P12 P19 PN12 --groups 1
R=(--method rocketpfn --rocket-no-norm --rocket-gpu --groups 1 --tag nonorm_g1_gpu_a100)
for s in 1 2 3 4 5; do
  PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py "${R[@]}" --split $s
  PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset P19 "${R[@]}" --split $s
  PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PN12 "${R[@]}" --split $s
done
"$PY" scripts/profile_stages.py --exps full --datasets P12,P19,PN12 --method rocketpfn_nonorm_gpu --members 1
echo "===== all done"
