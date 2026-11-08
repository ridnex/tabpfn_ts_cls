#!/bin/bash
#SBATCH --job-name=ivgrid
#SBATCH --gres=gpu:v100:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Interval method, members x TabPFN estimators grid {1,2,4,8}^2 on Raindrop split(s).
# 2 GPUs: two workers, cases split so each GPU gets ~112 of the 225 forward passes.
# 1 GPU (--gres=gpu:v100:1 --cpus-per-task=6): all cases in turn on GPU 0.
# Rows -> results/raindrop_{p12,p19}.csv, method interval_k{K}_m{M}e{E}.
# Env: K (questions per member, default 512).
# Usage: sbatch --job-name=ivgrid-p12 scripts/iv_grid.sbatch P12 ["splits", default "1"]
#        sbatch --job-name=ivgrid-p19-k256 --export=ALL,K=256 scripts/iv_grid.sbatch P19
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=${1:?P12 or P19}
SPLITS=${2:-1}
K=${K:-512}
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
echo "GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ') PY: $PY  DS=$DS splits=$SPLITS K=$K"

# members x estimators; A = 113 passes, B = 112 passes
A="8x8 8x2 2x8 2x4 4x1 1x4 1x1"
B="8x4 4x8 4x4 8x1 4x2 1x8 2x2 2x1 1x2"

run_case() {  # $1 = MxE
    local M=${1%x*} E=${1#*x}
    local TAG="k${K}_m${M}e${E}"
    local S
    for S in $SPLITS; do
    # resume: skip (case, split) already in the results CSV
    if grep -q ",interval_${TAG},${S}," "results/raindrop_${DS,,}.csv" 2>/dev/null; then
        echo "[skip] $TAG split $S already done"; continue
    fi
    echo "===== $DS $TAG split $S GPU $CUDA_VISIBLE_DEVICES ($(date -u +%F' '%H:%M:%S) UTC)"
    if [ "$DS" = P12 ]; then
        "$PY" scripts/eval_raindrop_p12.py --method interval --split "$S" --n-jobs 6 \
            --iv-k "$K" --iv-members "$M" --iv-estimators "$E" --tag "$TAG"
    else
        "$PY" scripts/eval_raindrop.py --dataset "$DS" --method interval --split "$S" --n-jobs 6 \
            --iv-k "$K" --iv-members "$M" --iv-estimators "$E" --tag "$TAG"
    fi
    done
}
worker() {  # $1 = GPU index, rest = cases
    export CUDA_VISIBLE_DEVICES=$1; shift
    for c in "$@"; do run_case "$c"; done
}
NGPU=$(nvidia-smi -L | wc -l)
if [ "$NGPU" -ge 2 ]; then
    worker 0 $A > "logs/ivgrid-$DS-k$K-${SLURM_JOB_ID:-x}-gpu0.log" 2>&1 &
    worker 1 $B > "logs/ivgrid-$DS-k$K-${SLURM_JOB_ID:-x}-gpu1.log" 2>&1 &
    wait
else
    worker 0 $A $B > "logs/ivgrid-$DS-k$K-${SLURM_JOB_ID:-x}-gpu0.log" 2>&1
fi
grep -h "\[ok\]" logs/ivgrid-"$DS"-k"$K"-"${SLURM_JOB_ID:-x}"-gpu*.log
echo "===== done ($(date -u +%F' '%H:%M:%S) UTC)"
