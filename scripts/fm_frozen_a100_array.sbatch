#!/bin/bash
#SBATCH --job-name=fm-frozen-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --array=0-5
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Training-free TIC-FM and frozen UniShape (scripts/fm_frozen_new.py), A100; task = (dataset, fm), 5 splits one process each.
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(P12 P19 PAM P12 P19 PAM); FM=(ticfm ticfm ticfm unishape unishape unishape); i=$SLURM_ARRAY_TASK_ID
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  ${DS[$i]} ${FM[$i]}"
for s in 1 2 3 4 5; do
  PYTHONPATH="$PROJ/src:$PROJ/scripts" "$PY" scripts/fm_frozen_new.py --dataset ${DS[$i]} --fm ${FM[$i]} --split $s --tag a100 || echo "FAILED ${DS[$i]} ${FM[$i]} split $s"
done
echo "===== all done ($(date -u +%T))"
