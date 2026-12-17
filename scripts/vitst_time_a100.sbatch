#!/bin/bash
#SBATCH --job-name=vitst-time-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --array=0-1
# ViTST timing (full training, split 1), one dataset per task -> results/plm_timing.csv. Needs vitst_images.sbatch first.
set -uo pipefail
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1; unset PYTHONPATH
DSS=(P12 P19); DS=${DSS[$SLURM_ARRAY_TASK_ID]}
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)  host: $(hostname)  $DS"
export IMG_S=$(cat /ibex/user/zharkyy/third_party_src/ViTST_run/img_$DS.sec)
cd /ibex/user/zharkyy/third_party_src/ViTST_run/code/Vision-Text
/ibex/user/zharkyy/conda-environments/vitst/bin/python /ibex/user/zharkyy/tabpfn_ts_cls/scripts/vitst_time.py $DS || { echo "FAILED $DS"; exit 1; }
echo "===== done"
