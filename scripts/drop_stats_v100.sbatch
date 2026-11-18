#!/bin/bash
#SBATCH --job-name=drop-stats-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=03:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Sensor-drop test for the Stats baseline (arXiv 2602.19531) + TabPFN-3 defaults, WITH static,
# P12 / P19 / PAM, 5 Raindrop splits, V100. Sensors hidden on test only, train untouched; same
# fixed sets as drop_sensors_v100.sbatch / drop_random_v100.sbatch:
#   ranked : Raindrop IG density ranking, ratios 0 (reference) / 10..50 %  -> tag v100_drop<r>
#   random : KEDGN / DBGL uniform fixed set (seed = split), ratios 10..50 % -> tag v100_rdrop<r>
# -> results/stats_baseline.csv, methods stats_tabpfn_v100_drop<r> / stats_tabpfn_v100_rdrop<r>
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
for s in 1 2 3 4 5; do
  for r in 0 10 20 30 40 50; do
    for mode in ranked random; do
      [ "$r" = 0 ] && [ "$mode" = random ] && continue
      tag=v100_drop$r; [ "$mode" = random ] && tag=v100_rdrop$r
      echo "===== split $s $mode $r% ($(date -u +%T))"
      for ds in P12 P19 PAM; do
        "$PY" scripts/eval_stats.py --dataset $ds --method stats_tabpfn --split $s --tag $tag \
          --drop-mode $mode --drop-ratio $(awk "BEGIN{print $r/100}")
      done
    done
  done
done
echo "===== all done ($(date -u +%T))"
