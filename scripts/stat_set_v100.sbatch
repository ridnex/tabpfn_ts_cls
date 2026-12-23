#!/bin/bash
#SBATCH --job-name=stat-set-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=05:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Testing statistics: ours 256-8-1 (GPU features, 1 estimator sees all columns, static), 5 Raindrop splits.
# 15 cases: all 7 stats (reference) + each stat alone (7) + all 7 minus one (7). Sensors / windows as in the
# default draw, K = 256 always (dropped-stat questions get a random kept stat). Usage: sbatch ... P12|P19|PAM [all|loo]
# loo = only the 7 leave-one-out cases. "--iv-stat-set=-x" needs the "=" (a bare -x is read as a flag).
# Tags interval_k256_m8e1_gpu_set{all|<stat>|no<stat>}_v100 -> results/raindrop_{p12,p19,pam}.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=${1:?dataset P12|P19|PAM}
if [ "$DS" = P12 ]; then E=(scripts/eval_raindrop_p12.py); else E=(scripts/eval_raindrop.py --dataset $DS); fi
STATS=(mean std min max last slope count)
CASES=(all); for s in "${STATS[@]}"; do CASES+=("$s"); done; for s in "${STATS[@]}"; do CASES+=("-$s"); done
if [ "${2:-all}" = loo ]; then CASES=("${CASES[@]:8}"); fi
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS"
rc=0
for c in "${CASES[@]}"; do
  if [ "$c" = all ]; then F=(); T=all; else F=("--iv-stat-set=$c"); T=${c/#-/no}; fi
  for s in 1 2 3 4 5; do
    echo "===== $DS set $T split $s ($(date -u +%T))"
    "$PY" "${E[@]}" --method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 "${F[@]}" \
      --split $s --tag k256_m8e1_gpu_set${T}_v100 || { echo "FAILED $DS $T split $s"; rc=1; }
  done
done
echo "===== done ($(date -u +%T))"; exit $rc
