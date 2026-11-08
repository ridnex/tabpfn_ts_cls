#!/bin/bash
# Submit the hybrid Stage 2 distillation chain (run only after the user's OK):
#   2 data smoke (V100)    ─afterok─> 6 full distill (A100) ─afterok─> 7 final Raindrop (V100)
#   3 distill smoke (A100) runs in parallel with 6; if 3 fails, a CPU job cancels 6, 7, 5
#                                     └─ 150 min after 6 starts ─> 5 probe gate (V100; report only, cancels nothing)
set -euo pipefail
cd /ibex/user/zharkyy/tabpfn_ts_cls
# --skip-data: reuse a passed data smoke (runs/distill_data_smoke/PASSED)
if [ "${1:-}" = "--skip-data" ]; then
  test -f runs/distill_data_smoke/PASSED
  J2=none; DEP=""
else
  J2=$(sbatch --parsable --gres=gpu:v100:1 --time=01:00:00 scripts/distill_check.sbatch --data)
  DEP=":$J2"
fi
J3=$(sbatch --parsable scripts/distill_smoke.sbatch)
# Training queues together with the smoke; a 5-min CPU job cancels 6, 7, 5 if the smoke fails.
J6=$(sbatch --parsable --time=18:00:00 --export=ALL,REQUIRE_SMOKE=0 \
     ${DEP:+--kill-on-invalid-dep=yes --dependency=afterok$DEP} \
     scripts/distill_train.sbatch configs/distill_s2.yaml)
J7=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=afterok:$J6 scripts/distill_raindrop.sbatch)
J5=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency=after:$J6+150 \
     --export=ALL,RUN=distill_s2,TRAIN_JOB=$J6 scripts/distill_gate.sbatch)
JK=$(sbatch --parsable -p batch -c 1 --mem=1G --time=00:05:00 --job-name=dist-kill \
     --kill-on-invalid-dep=yes --dependency=afternotok:$J3 --output=logs/dist-kill-%j.out \
     --wrap "scancel $J6 $J7 $J5; echo cancelled $J6 $J7 $J5")
echo "{\"kill_if_smoke_fails\": $JK, \"data_smoke\": \"$J2\", \"distill_smoke\": $J3, \"train\": $J6, \"gate\": $J5, \"raindrop\": $J7}" \
  | tee runs/distill_jobs.json
