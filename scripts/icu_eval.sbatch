#!/bin/bash
#SBATCH --job-name=icu-eval
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=16:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# sbatch [--gres=gpu:a100:1] scripts/icu_eval.sbatch <MIMIC3K|MIMIC4|EICU> <gpu tag, e.g. v100>
# 48 h in-hospital mortality, as P12 / P19 / PAM / MIMIC3: ours 256-8-1 vs RocketPFN masked g1,
# 5 runs x (drop0 + random test sensor drop 10-50%), static as in the npz (MIMIC3K: none).
# MIMIC3K has one fixed split (KEDGN / DBGL): run s uses method seed s-1 (--iv-seed / --rocket-seed) and drops
# sensor set s; the other datasets: split s, default seeds (as P12 / P19 / PAM).
# -> results/raindrop_<ds>.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=$1; G=$2
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS"
R="scripts/eval_raindrop.py --dataset $DS"
for MT in "interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1|k256_m8e1_gpu_$G|--iv-seed" \
          "rocketpfn --rocket-no-norm --rocket-masked --groups 1|masked_g1_gpu_$G|--rocket-seed"; do
  IFS='|' read -r M T SF <<< "$MT"
  for s in 1 2 3 4 5; do
    S=""; [ "$DS" = MIMIC3K ] && S="$SF $((s - 1))"
    echo "===== $T split $s ratio 0 ($(date -u +%T))"
    PYTHONPATH=src "$PY" $R --method $M $S --split $s --tag ${T}_drop0 || exit 1
    for r in 10 20 30 40 50; do
      echo "===== $T split $s ratio $r% ($(date -u +%T))"
      PYTHONPATH=src "$PY" $R --method $M $S --split $s --drop-mode random --drop-ratio $(awk "BEGIN{print $r/100}") \
        --tag ${T}_rdrop$r || exit 1
    done
  done
done
echo "===== all done ($(date -u +%T))"
