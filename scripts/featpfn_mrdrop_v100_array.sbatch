#!/bin/bash
#SBATCH --job-name=featpfn-mrdrop-v100
#SBATCH --time=24:00:00
#SBATCH --array=0-14
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Hidden-sensor test (0, 10..50 %) of MultiRocket 6250 + TabPFN-3 default, one (dataset, split) per task.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DSS=(P12 P19 PAM); DS=${DSS[$((SLURM_ARRAY_TASK_ID / 5))]}; s=$((SLURM_ARRAY_TASK_ID % 5 + 1))
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS split $s"
"$PY" scripts/eval_featpfn_drop.py --dataset $DS --split $s --method ts2_mr --mr-kernels 6250 --tag full_v100 \
  || { echo "FAILED $DS split $s"; exit 1; }
echo "===== done ($(date -u +%T))"
