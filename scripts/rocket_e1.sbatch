#!/bin/bash
#SBATCH --job-name=rocket-e1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=03:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# RocketPFN no-norm (10 groups x 1000 kernels) with 1 TabPFN estimator per group, A100.
# Accuracy: P12 + P19, 5 Raindrop splits, tag rocketpfn_nonorm_e1 -> results/raindrop_{p12,p19}.csv
# Timing: full profile split 1 (feat / prep / S1 / S2 / S3 / dec / others) -> results/profile_stages.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
R=(--method rocketpfn --rocket-no-norm --rocket-estimators 1 --tag nonorm_e1 --n-jobs "${SLURM_CPUS_PER_TASK:-6}")
for s in 1 2 3 4 5; do
  PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py "${R[@]}" --split $s
  PYTHONPATH=src "$PY" scripts/eval_raindrop.py --dataset P19 "${R[@]}" --split $s
done
"$PY" scripts/profile_stages.py --exps full --datasets P12,P19 --method rocketpfn_nonorm --members 10 --estimators 1
echo "===== all done"
