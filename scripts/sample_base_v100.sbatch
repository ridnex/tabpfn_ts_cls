#!/bin/bash
#SBATCH --job-name=sample-base-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --array=0-29
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Small-train test for RocketPFN (no filling) and Mantis + TabPFN-3, same subsets as ours (scripts/eval_sample.py).
# task i: method = i / 15 (rocketpfn, mantis), dataset = (i % 15) / 5 (P12, P19, PAM), split = i % 5 + 1.
# Fractions 5/10/25/50 % x 3 draws + 100 % once (check vs paper rows). -> results/sample_raindrop.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
export HF_HUB_OFFLINE=1
cd "$PROJ"
i=$SLURM_ARRAY_TASK_ID
MS=(rocketpfn mantis); DSS=(P12 P19 PAM)
M=${MS[$((i / 15))]}; DS=${DSS[$(( (i % 15) / 5 ))]}; S=$(( i % 5 + 1 ))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $M $DS split $S"
PYTHONPATH="$PROJ/src:$PROJ/scripts" "$PY" scripts/eval_sample.py --dataset $DS --split $S --method $M \
  --fracs 0.05,0.1,0.25,0.5,1 || { echo "FAILED $M $DS split $S"; exit 1; }
echo "===== done ($(date -u +%T))"
