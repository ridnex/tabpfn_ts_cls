#!/bin/bash
#SBATCH --job-name=mtm-val81-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=08:00:00
#SBATCH --array=0-59
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# MTM small-train test with train AND validation cut by the same share (8:1 kept), test full (scripts/mtm_sample.py --val-sub).
# task i: dataset = i / 20 (P12, P19, PAM), split = (i % 20) / 4 + 1, frac = (0.05 0.1 0.25 0.5)[i % 4].
# 100 % = earlier mtm_v100_drop0 rows. -> results/sample_raindrop.csv (method mtm_val81)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
i=$SLURM_ARRAY_TASK_ID
DSS=(P12 P19 PAM); FR=(0.05 0.1 0.25 0.5)
DS=${DSS[$((i / 20))]}; S=$(( (i % 20) / 4 + 1 )); F=${FR[$((i % 4))]}
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  MTM $DS split $S frac $F"
"$PY" scripts/mtm_sample.py --dataset $DS --split $S --frac $F --val-sub || { echo "FAILED $DS split $S frac $F"; exit 1; }
echo "===== done ($(date -u +%T))"
