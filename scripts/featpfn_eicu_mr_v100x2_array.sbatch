#!/bin/bash
#SBATCH --job-name=featpfn-eicu-mr-v100
#SBATCH --gres=gpu:v100:2
#SBATCH --cpus-per-task=6
#SBATCH --mem=180G
#SBATCH --time=24:00:00
#SBATCH --array=2-4
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Hidden-sensor test (0, 10..50 %) of catch22, MASHT, MultiRocket + TabPFN-3 default on EICU.
# Array 0-4 = MultiRocket 6250 split 1-5 (tag full_v100); 5 = catch22 + MASHT, 5 splits (tag v100). Static, own 80/10/10 splits.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*}  # one GPU computes; a second one is requested only for host memory
DS=EICU; i=$SLURM_ARRAY_TASK_ID
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS task $i"
rc=0
if [ $i -lt 5 ]; then
  "$PY" scripts/eval_featpfn_drop.py --dataset $DS --split $((i + 1)) --method ts2_mr --mr-kernels 6250 --tag full_v100 --rows-chunk 5000 || { echo "FAILED $DS MR split $((i + 1))"; rc=1; }
else
  for s in 1 2 3 4 5; do for M in ts2_c22 masht; do
    "$PY" scripts/eval_featpfn_drop.py --dataset $DS --split $s --method $M --tag v100 || { echo "FAILED $DS $M split $s"; rc=1; }
  done; done
fi
echo "===== done ($(date -u +%T))"; exit $rc
