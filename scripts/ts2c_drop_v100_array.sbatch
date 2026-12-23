#!/bin/bash
#SBATCH --job-name=ts2c-drop-v100
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=90G
#SBATCH --time=01:30:00
#SBATCH --array=0-24%10
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
# TimeSen2Crop, KEDGN / DBGL variable discarding: random fixed set of bands (seed = split) hidden on TEST only.
# 1 task = 1 split x 1 ratio, both methods. 9 bands: 10/20/30/40/50% -> 1/2/3/4/5 bands (0.51: 4.5 rounds up, else 40% = 50%).
# -> results/raindrop_ts2c.csv, tags *_v100_rdrop<r> (ratio 0 = the earlier *_v100 rows)
set -uo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)"
IV="--method interval --iv-gpu --iv-k 256 --iv-members 8 --iv-estimators 1 --tag k256_m8e1_gpu_v100"
RM="--method rocketpfn --rocket-no-norm --rocket-masked --groups 1 --tag masked_g1_gpu_v100"
s=$((SLURM_ARRAY_TASK_ID / 5 + 1)); i=$((SLURM_ARRAY_TASK_ID % 5)); R=(10 20 30 40 50); Q=(0.1 0.2 0.3 0.4 0.51); r=${R[$i]}
E="scripts/eval_raindrop.py --dataset TS2C --split $s --drop-mode random --drop-ratio ${Q[$i]}"
echo "===== split $s ratio $r% ($(date -u +%T))"
for M in "$IV" "$RM"; do "$PY" $E ${M}_rdrop$r; done
echo "===== all done ($(date -u +%T))"
