#!/bin/bash
#SBATCH --job-name=cmp-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:30:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Accuracy (AUROC / AUPRC) + total time, 5 splits, all 4 methods on ONE node (fair timing):
#   flat TabPFN | RocketPFN no-norm (10x1000, 8 est) | ours 512-8-8 GPU feats | ours 256-8-1 GPU feats
# Methods alternate inside each split, so a time-out leaves every method with the same splits.
#   sbatch --export=ALL,DS=P12 scripts/compare_a100.sbatch            (with static)
#   sbatch --export=ALL,DS=P12,NOSTATIC=1 scripts/compare_a100.sbatch (without static)
# DS = P12 | P19 | PN12 -> results/raindrop_{p12,p19,pn12}.csv, tags *_a100[_nostatic]
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
SUF=a100; NS=()
[ -n "${NOSTATIC:-}" ] && { SUF=a100_nostatic; NS=(--no-static); }
if [ "$DS" = P12 ]; then E=(scripts/eval_raindrop_p12.py); else E=(scripts/eval_raindrop.py --dataset "$DS"); fi
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  ds: $DS  tag suffix: $SUF  host: $(hostname)"
for s in 1 2 3 4 5; do
  echo "===== split $s ($(date -u +%T))"
  PYTHONPATH=src "$PY" "${E[@]}" --split $s "${NS[@]}" --method flat --tag "$SUF"
  PYTHONPATH=src "$PY" "${E[@]}" --split $s "${NS[@]}" --method rocketpfn --rocket-no-norm --n-jobs 6 --tag "nonorm_$SUF"
  PYTHONPATH=src "$PY" "${E[@]}" --split $s "${NS[@]}" --method interval --iv-gpu --iv-k 512 --iv-members 8 --tag "k512_m8e8_gpu_$SUF"
  PYTHONPATH=src "$PY" "${E[@]}" --split $s "${NS[@]}" --method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --tag "k256_m8e1_gpu_$SUF"
done
echo "===== all done ($(date -u +%T))"
