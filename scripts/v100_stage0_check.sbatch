#!/bin/bash
#SBATCH --job-name=s0-v100-check
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
#SBATCH --error=/ibex/user/zharkyy/tabpfn_ts_cls/logs/%x-%j.out
# V100 (fp16) preflight for train-free Stage 0 evals:
# 1) A512x4 parity vs its A100 run on 3 small datasets, 2) A2048x2 on the biggest datasets (memory).
# Exits non-zero on any FAILED row or parity gap > 0.04 (Coffee: 1 error = 0.036).
set -euo pipefail
source /ibex/user/zharkyy/tabpfn_ts_cls/scripts/env.sh
cd "$PROJ"
D=results/_v100_check; rm -rf "$D"; mkdir -p "$D"
"$PY" scripts/eval_ucr.py --ckpt runs/stage0_A512x4_init/best.pt --tag v100chk --n-estimators 8 --member-seeds \
    --only Coffee,Wine,GunPoint --out "$D/a512.csv"
"$PY" scripts/eval_ucr.py --ckpt runs/stage0_A2048x2_init/best.pt --tag v100chk --n-estimators 8 --member-seeds \
    --only ElectricDevices,StarLightCurves,Rock,UWaveGestureLibraryAll --out "$D/a2048.csv"
"$PY" - <<'PY'
import pandas as pd
a = pd.read_csv("results/_v100_check/a512.csv"); b = pd.read_csv("results/_v100_check/a2048.csv")
ref = pd.read_csv("results/ucr_stage0_A512x4_phaseinit_e8/resample_00.csv").set_index("dataset").accuracy
bad = [r for d in (a, b) for r in d.itertuples() if str(r.notes).startswith("FAILED") or pd.isna(r.accuracy)]
gap = (a.set_index("dataset").accuracy - ref.reindex(a.dataset).values).abs()
print(a[["dataset", "accuracy"]].assign(a100=ref.reindex(a.dataset).values).to_string())
print(b[["dataset", "accuracy", "total_time", "notes"]].to_string())
assert not bad, f"FAILED rows: {bad}"
assert (gap <= 0.04).all(), f"V100 vs A100 parity gap: {gap.to_dict()}"
print("[check] PASSED")
PY
