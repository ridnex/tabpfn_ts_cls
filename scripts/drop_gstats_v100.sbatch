#!/bin/bash
#SBATCH --job-name=drop-gstats-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:30:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Sensor-drop test for Option A, P12 only, V100, 5 splits, ratios 0/10/20/30/40/50%:
# Raindrop fixed leave-sensors-out on test (IG density ranking), removed sensors = NaN.
# Same protocol as scripts/drop_sensors_v100.sbatch; tag ..._gstats_default_v100_drop$r
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
for s in 1 2 3 4 5; do
  for r in 0 10 20 30 40 50; do
    echo "===== split $s ratio $r% ($(date -u +%T))"
    PYTHONPATH=src "$PY" scripts/eval_raindrop_p12.py --method interval --iv-gpu --iv-global-stats --iv-tabpfn-default \
      --iv-k 256 --iv-members 8 --iv-estimators 1 --tag k256_m8e1_gpu_gstats_default_v100_drop$r \
      --split $s --drop-ratio $(awk "BEGIN{print $r/100}")
  done
done
echo "===== all done ($(date -u +%T))"
