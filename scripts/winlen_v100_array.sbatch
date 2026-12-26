#!/bin/bash
#SBATCH --job-name=winlen-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=16:00:00
#SBATCH --array=0-2
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# Test 2, short vs long windows. Ours 256-8-1 GPU (same args as drop_random_v100 IV), only the window lengths change:
#   short : log-uniform in [Lmin, sqrt(Lmin L)]   long : [sqrt(Lmin L), L]   full : whole record (length L)
# (Lmin = default max(3, L/64); both = baseline interval_k256_m8e1_gpu_v100_*.) Task = dataset (P12 / P19 / PAM).
# 5 splits x (drop0 + random test drop 10-50%) -> interval_k256_m8e1_gpu_len{short,long,full}_v100_*
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
DS=(P12 P19 PAM); ds=${DS[$SLURM_ARRAY_TASK_ID]}
if [ "$ds" = P12 ]; then RUN="scripts/eval_raindrop_p12.py"; else RUN="scripts/eval_raindrop.py --dataset $ds"; fi
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $ds"
for V in short long full; do
  M="--method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --iv-lens $V"
  for s in 1 2 3 4 5; do
    echo "===== $V $ds split $s ratio 0 ($(date -u +%T))"
    PYTHONPATH=src "$PY" $RUN $M --split $s --tag k256_m8e1_gpu_len${V}_v100_drop0 || exit 1
    for r in 10 20 30 40 50; do
      echo "===== $V $ds split $s ratio $r% ($(date -u +%T))"
      PYTHONPATH=src "$PY" $RUN $M --split $s --drop-mode random --drop-ratio $(awk "BEGIN{print $r/100}") \
        --tag k256_m8e1_gpu_len${V}_v100_rdrop$r || exit 1
    done
  done
done
echo "===== all done ($(date -u +%T))"
