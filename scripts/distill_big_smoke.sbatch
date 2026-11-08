#!/bin/bash
#SBATCH --job-name=v5bbig-smoke
#SBATCH --gres=gpu:v100:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# Big-task smoke (2 V100, workers on GPU 1): 100 steps, resume to 200, checks in fine-tune mode
# (val CE may rise <= 5%, up to 10% skipped tasks), then memory / speed / OOM summary.
#   sbatch scripts/distill_big_smoke.sbatch configs/distill_v5bbig_smoke.yaml
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DISTILL_WORKER_GPU=1 DISTILL_WORKERS=2
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ' ')  config: $1"
NAME=$(grep -m1 '^name:' "$1" | awk '{print $2}')
rm -rf "runs/$NAME"
"$PY" -m tsfm.distill --config "$1" --stop-at 100 2>&1 | tee "runs_${NAME}_a.log"
"$PY" -m tsfm.distill --config "$1" --resume 2>&1 | tee "runs_${NAME}_b.log"
"$PY" scripts/distill_checks.py --train-verify --run "$NAME" --finetune --max-skip 0.1 || true
echo "== big summary"
echo "OOM-skipped tasks: $(cat runs_${NAME}_a.log runs_${NAME}_b.log | grep -c '\[oom\]')"
cat runs_${NAME}_a.log runs_${NAME}_b.log | grep '\[oom\]' | head -5
"$PY" - "$NAME" <<'PY'
import csv, sys
tl = list(csv.DictReader(open(f"runs/{sys.argv[1]}/train_log.csv")))
f = lambda k: [float(r[k]) for r in tl if r.get(k) not in (None, "")]
print(f"max mem_gb {max(f('mem_gb')):.1f}  mean s_per_step {sum(f('s_per_step'))/len(tl):.1f}  "
      f"trained_h {f('trained_h')[-1]:.2f}  data_wait_s {f('data_wait_s')[-1]:.0f}")
vl = list(csv.DictReader(open(f"runs/{sys.argv[1]}/val_log.csv")))
print({k: v for k, v in vl[-1].items() if k.startswith(("val_ce", "val_kl", "big", "ts_ce", "table_ce"))})
PY
rm -f runs_${NAME}_a.log runs_${NAME}_b.log
