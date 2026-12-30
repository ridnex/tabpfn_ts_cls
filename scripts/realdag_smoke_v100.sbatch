#!/bin/bash
#SBATCH --job-name=realdag-smoke
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --array=0-7
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Smoke for scripts/eval_realdag.py, independent parts side by side:
# 0-2 checks 1-4 on P12 / PAM / P19 | 3-4 every table + both models on a small subset (P12 + label check, PAM)
# 5-7 full size, 1 member, split 1 (time + memory; R0 tries pooling 1, 2, 4 until it fits). -> results/realdag_smoke/
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
OUT=results/realdag_smoke/$SLURM_ARRAY_JOB_ID
E="$PY scripts/eval_realdag.py"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  task $SLURM_ARRAY_TASK_ID"
full() {  # dataset
  $E --mode main --dataset $1 --members 1 --tables D1,D2,B1,B2,B3,B4 --out-dir $OUT/full || return 1
  for p in 1 2 4; do
    echo "== R0 $1 pool $p"
    $E --mode main --dataset $1 --members 1 --tables R0 --r0-pool $p --out-dir $OUT/full_r0p$p && return 0
  done
  return 1
}
case $SLURM_ARRAY_TASK_ID in
  0) $E --mode checks --check-datasets P12 --out-dir $OUT/c0 ;;
  1) $E --mode checks --check-datasets PAM --out-dir $OUT/c1 ;;
  2) $E --mode checks --check-datasets P19 --out-dir $OUT/c2 ;;
  3) $E --mode main --dataset P12 --members 2 --max-train 500 --out-dir $OUT/small && $E --mode label --dags 2 --out-dir $OUT/small ;;
  4) $E --mode main --dataset PAM --members 2 --max-train 500 --out-dir $OUT/small ;;
  5) full P12 ;;
  6) full P19 ;;
  7) full PAM ;;
esac
rc=$?
echo "===== task $SLURM_ARRAY_TASK_ID exit $rc ($(date -u +%T))"
exit $rc
