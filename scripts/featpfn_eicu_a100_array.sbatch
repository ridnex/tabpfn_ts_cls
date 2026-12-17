#!/bin/bash
#SBATCH --job-name=featpfn-eicu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --array=0-5
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Hidden-sensor test (0, 10..50 %) of catch22, MASHT, MultiRocket + TabPFN-3 default on EICU.
# Array 0-4 = MultiRocket 6250 split 1-5 (tag full_a100); 5 = catch22 + MASHT, 5 splits (tag a100). Static, own 80/10/10 splits.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=EICU; i=$SLURM_ARRAY_TASK_ID
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS task $i"
rc=0
if [ $i -lt 5 ]; then
  "$PY" scripts/eval_featpfn_drop.py --dataset $DS --split $((i + 1)) --method ts2_mr --mr-kernels 6250 --tag full_a100 || { echo "FAILED $DS MR split $((i + 1))"; rc=1; }
else
  for s in 1 2 3 4 5; do for M in ts2_c22 masht; do
    "$PY" scripts/eval_featpfn_drop.py --dataset $DS --split $s --method $M --tag a100 || { echo "FAILED $DS $M split $s"; rc=1; }
  done; done
fi
echo "===== done ($(date -u +%T))"; exit $rc
