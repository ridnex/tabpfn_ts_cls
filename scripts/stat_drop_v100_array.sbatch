#!/bin/bash
#SBATCH --job-name=stat-drop-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=08:00:00
#SBATCH --array=0-29
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Testing statistics under variable discarding. Ours 256-8-1 (GPU features, 1 estimator sees all columns, static),
# 5 splits, V100. Drop protocol as before (KEDGN / DBGL): ratio 0, or a uniformly RANDOM fixed sensor set
# (seed = split) hidden on test only, train untouched, 10..50 %.
# 18 stat cases: all 7 | each stat alone (7) | all minus one (7) | last+count, level (mean/last/min/max),
#   level+count. Sensors / windows as in the default draw, K = 256 always.
# Task = (dataset, ratio): dataset = i / 6 in P12 P19 PAM MIMIC3 EICU, ratio = (i % 6) * 10 %.
# P12 / P19 / PAM at ratio 0: only the 3 groups (the other 15 cases ran in stat_set_v100.sbatch).
# Tags interval_k256_m8e1_gpu_set<case>_v100 (ratio 0) / ..._v100_rdrop<r> -> results/raindrop_<ds>.csv
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
i=$SLURM_ARRAY_TASK_ID
DSS=(P12 P19 PAM MIMIC3 EICU); DS=${DSS[$((i / 6))]}; R=$(( (i % 6) * 10 ))
if [ "$DS" = P12 ]; then E=(scripts/eval_raindrop_p12.py); else E=(scripts/eval_raindrop.py --dataset $DS); fi
STATS=(mean std min max last slope count)
# case = "tag|--iv-stat-set value" (empty value = all 7). "=" is needed: a bare -x is read as a flag.
CASES=("all|"); for s in "${STATS[@]}"; do CASES+=("$s|$s"); done; for s in "${STATS[@]}"; do CASES+=("no$s|-$s"); done
GRP=("last_count|last,count" "level|mean,last,min,max" "level_count|mean,last,min,max,count")
if [ $R -eq 0 ] && [[ $DS =~ ^(P12|P19|PAM)$ ]]; then CASES=("${GRP[@]}"); else CASES+=("${GRP[@]}"); fi
if [ $R -eq 0 ]; then D=(); SUF=""; else D=(--drop-mode random --drop-ratio $(awk "BEGIN{print $R/100}")); SUF="_rdrop$R"; fi
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS ratio $R%  ${#CASES[@]} cases"
rc=0
for c in "${CASES[@]}"; do
  IFS='|' read -r T V <<< "$c"
  if [ -z "$V" ]; then F=(); else F=("--iv-stat-set=$V"); fi
  for s in 1 2 3 4 5; do
    echo "===== $DS set $T ratio $R split $s ($(date -u +%T))"
    "$PY" "${E[@]}" --method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 "${F[@]}" "${D[@]}" \
      --split $s --tag k256_m8e1_gpu_set${T}_v100${SUF} || { echo "FAILED $DS $T ratio $R split $s"; rc=1; }
  done
done
echo "===== done ($(date -u +%T))"; exit $rc
