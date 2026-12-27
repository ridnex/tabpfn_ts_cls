#!/bin/bash
#SBATCH --job-name=mtm-steps-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --array=0-74
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# MTM small-train, train + validation cut by the same share (8:1), test full, SAME STEP BUDGET as 100 % (scripts/mtm_sample.py --val-sub --step-budget).
# task i: dataset = i / 25 (P12, P19, PAM), split = (i % 25) / 5 + 1, frac = (0.01 0.05 0.1 0.25 0.5)[i % 5].
# 100 % = earlier mtm_v100_drop0 rows. -> results/sample_raindrop.csv (method mtm_val81_steps)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
i=$SLURM_ARRAY_TASK_ID
DSS=(P12 P19 PAM); FR=(0.01 0.05 0.1 0.25 0.5)
DS=${DSS[$((i / 25))]}; S=$(( (i % 25) / 5 + 1 )); F=${FR[$((i % 5))]}
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  MTM $DS split $S frac $F"
"$PY" scripts/mtm_sample.py --dataset $DS --split $S --frac $F --val-sub --step-budget || { echo "FAILED $DS split $S frac $F"; exit 1; }
echo "===== done ($(date -u +%T))"
