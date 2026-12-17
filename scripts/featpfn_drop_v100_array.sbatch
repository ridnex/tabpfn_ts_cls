#!/bin/bash
#SBATCH --job-name=featpfn-drop-v100
#SBATCH --time=06:00:00
#SBATCH --array=0-2
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Hidden-sensor test (0, 10..50 %) of catch22 and MASHT + TabPFN-3 default, one dataset per task, 5 splits.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DSS=(P12 P19 PAM); DS=${DSS[$SLURM_ARRAY_TASK_ID]}
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS"
rc=0
for s in 1 2 3 4 5; do for M in ts2_c22 masht; do
  "$PY" scripts/eval_featpfn_drop.py --dataset $DS --split $s --method $M --tag v100 || { echo "FAILED $DS $M split $s"; rc=1; }
done; done
echo "===== done ($(date -u +%T))"; exit $rc
