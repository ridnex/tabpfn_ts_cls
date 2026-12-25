#!/bin/bash
#SBATCH --job-name=infomodel-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=04:00:00
#SBATCH --array=0-9
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Information vs model (scripts/eval_info_vs_model.py): ours table vs RocketPFN (masked g1) table vs both,
# with TabPFN-3, XGBoost, LogReg, Ridge. Array: 0-4 = P12 split 1-5, 5-9 = P19. -> results/info_vs_model.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
i=$SLURM_ARRAY_TASK_ID
DSS=(P12 P19); DS=${DSS[$((i / 5))]}
S=$(( i % 5 + 1 ))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS split $S"
"$PY" -W ignore scripts/eval_info_vs_model.py --dataset $DS --split $S
echo "===== done ($(date -u +%T))"
