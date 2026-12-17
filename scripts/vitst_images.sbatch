#!/bin/bash
#SBATCH --job-name=vitst-images
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%A_%a.out
#SBATCH --array=0-1
# ViTST: draw one picture per patient (split 1), authors' ConstructImage.py in 16 processes; wall time -> ViTST_run/img_<ds>.sec
set -uo pipefail
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 NP=16; unset PYTHONPATH
DSS=(P12 P19); DS=${DSS[$SLURM_ARRAY_TASK_ID]}
cd /ibex/user/zharkyy/third_party_src/ViTST_run/dataset/${DS}data/process_scripts
rm -f ../processed_data/ImageDict_list.npy; find ../processed_data/order_differ_*_split0_images -name '*.png' -delete
t0=$(date +%s); pids=()
for i in $(seq 0 15); do PID=$i /ibex/user/zharkyy/conda-environments/vitst/bin/python ConstructImage.py > /ibex/user/zharkyy/tabpfn_ts_cls/logs/vitst_img_${DS}_$i.log 2>&1 & pids+=($!); done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
sec=$(( $(date +%s) - t0 )); n=$(ls ../processed_data/order_differ_*_split0_images | wc -l)
echo "$DS pictures $n in ${sec}s on 16 CPUs rc $rc"
[ $rc -eq 0 ] && [ -s ../processed_data/ImageDict_list.npy ] || { echo "FAILED $DS"; exit 1; }
echo "$sec" > /ibex/user/zharkyy/third_party_src/ViTST_run/img_$DS.sec
