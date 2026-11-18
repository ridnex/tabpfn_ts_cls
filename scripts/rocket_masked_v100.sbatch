#!/bin/bash
#SBATCH --job-name=rocket-masked-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=02:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# RocketPFN, 1 group (1000 aeon kernels), NO gap filling: GPU masked Rocket on real observations
# only (partial convolution, NaN kept), no-norm, with static, V100 (copy of rocket_masked.sbatch).
# 1) accuracy + total time, 5 splits, tag rocketpfn_masked_g1_gpu_v100 -> results/raindrop_*.csv
# 2) stage profile split 1 (feat / prep / S1 / S2 / S3 / dec / others) -> results/profile_stages.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
R=(--method rocketpfn --rocket-no-norm --rocket-masked --groups 1 --tag masked_g1_gpu_v100)
for s in 1 2 3 4 5; do
  PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py "${R[@]}" --split $s
  PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset P19 "${R[@]}" --split $s
  PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset PN12 "${R[@]}" --split $s
done
"$PY" scripts/profile_stages.py --exps full --datasets P12,P19,PN12 --method rocketpfn_masked_gpu --members 1
echo "===== all done"
