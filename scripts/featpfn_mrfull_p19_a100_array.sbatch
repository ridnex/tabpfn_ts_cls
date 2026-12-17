#!/bin/bash
#SBATCH --job-name=featpfn-mrfull-p19-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --array=1-5
# Same as featpfn_mrfull_a100.sbatch (masked MultiRocket n_kernels=6250, 49,728 features, NO filling, TabPFN-3 default, static),
# P19 only, one split per task on one A100. Tag ts2_mr_full_a100.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
s=$SLURM_ARRAY_TASK_ID
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  P19 split $s"
PYTHONPATH=src "$PY" scripts/eval_featpfn.py --dataset P19 --split $s --method ts2_mr --mr-kernels 6250 --tag full_a100 || { echo "FAILED"; exit 1; }
echo "===== done ($(date -u +%T))"
