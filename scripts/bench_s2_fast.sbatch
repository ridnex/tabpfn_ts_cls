#!/bin/bash
#SBATCH --job-name=bench-s2
#SBATCH --account=pi-kalnisp
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=02:30:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Exact Stage 2 speed-ups (cached / fused RoPE, torch.compile S2). Extra args -> bench_s2_fast.py:
#   sbatch scripts/bench_s2_fast.sbatch                                  # V100, P19 split 1, 8 members
#   sbatch --gres=gpu:a100:1 --job-name=bench-s2-a100 scripts/bench_s2_fast.sbatch
#   sbatch --time=00:20:00 scripts/bench_s2_fast.sbatch --members 1      # quick
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export TORCHINDUCTOR_CACHE_DIR=/ibex/user/zharkyy/xdg_cache/inductor
export TRITON_CACHE_DIR=/ibex/user/zharkyy/xdg_cache/triton
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  PY: $PY  CPUs: ${SLURM_CPUS_PER_TASK}"
"$PY" scripts/bench_s2_fast.py "$@"
echo "===== exit $? ($(date -u +%F' '%H:%M:%S) UTC)"
