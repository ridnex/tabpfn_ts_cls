"""A100 training time of ISTS-PLM (KDD 2025, usail-hkust/ISTS-PLM 5c55fc9) on Raindrop P12 / P19, split 1, authors' code + settings.

    cd /ibex/user/zharkyy/third_party_src/ISTS_run && python .../ists_time.py P12 [--smoke]

Runs their classification.py with --epoch 1 (their script: always 20 epochs, patience 20, so no early stop) and times each part.
train_s estimate = 20 x (train epoch + validation epoch). Row -> results/plm_timing.csv.
Only change in their code: device from $ISTS_DEV (cuda). PLM weights: plms/ (HF files, re-saved with a weights-only loader).
"""
import csv
import itertools
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ds = sys.argv[1]
smoke = "--smoke" in sys.argv
SPLIT = int(next((x.split("=")[1] for x in sys.argv if x.startswith("--split=")), 1))
full = "--full" in sys.argv                     # real run of all 20 epochs (no estimate)
EP = (2 if smoke else 20) if full else 1
OUT = Path(__file__).resolve().parents[1] / "results" / "plm_timing.csv"
sys.path.insert(0, os.getcwd())
te = {"P12": "gpt", "P19": "bert"}[ds]          # their P12.sh / P19.sh
sys.argv = ["classification.py"] + (f"--batch 6 --lr 1e-3 --epoch {EP} --patience 20 --task {ds} --seed 0 --d_model 768 --max_len -1 "
    f"--n_classes 2 --gpu 0 --model istsplm --state def --n_te_plmlayer 6 --n_st_plmlayer 6 --semi_freeze --dropout 0.1 "
    f"--te_model {te} --st_model bert --sample_rate {0.002 if smoke else 1} --split {SPLIT}"
    + (f" --save_path ./save/s{SPLIT}/ --log ./logs/s{SPLIT}/" if SPLIT != 1 else "")).split()  # own checkpoint per split (name has no split)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import classification as C  # noqa: E402

T = {"train": [], "eval": []}
SEQ = []                                        # (kind, seconds, result) in call order


def timed(kind, fn):
    def w(model, data, *a, **k):
        if smoke and kind == "eval":
            data = list(itertools.islice(data, 2))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        r = fn(model, data, *a, **k)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        n = len(data)
        T[kind].append((time.perf_counter() - t, n))
        SEQ.append((kind, T[kind][-1][0], r))
        print(f"TIMING {ds} {kind} {T[kind][-1][0]:.1f}s ({n} batches)", flush=True)
        return r
    return w


C.train_epoch, C.eval_epoch = timed("train", C.train_epoch), timed("eval", C.eval_epoch)
if smoke:
    ev = C.evaluate_mc
    C.evaluate_mc = lambda l, p, n: (0,) * 6     # too few records for AUROC
t0 = time.perf_counter()
C.main()
whole = time.perf_counter() - t0
# order of eval calls in one epoch: validation, test (first epoch always best), final test after loading the checkpoint
tr, va, te_s = T["train"][0][0], T["eval"][0][0], T["eval"][-1][0]
if full:
    # per epoch: train, validation, then a test pass if validation improved; after the loop: final test of the best checkpoint
    loop = SEQ[:-1]
    tr_sum = sum(x[1] for x in loop if x[0] == "train")
    va_sum = test_in = 0.0
    for i, (k, sec, _) in enumerate(loop):
        if k == "eval":
            if loop[i - 1][0] == "train":
                va_sum += sec
            else:
                test_in += sec
    final = SEQ[-1]
    auroc = "" if smoke else final[2][1]
row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), method="ISTS-PLM", dataset=ds, split=SPLIT,
           epochs_run=1, epochs_full=20, train_epoch_s=round(tr, 1), val_epoch_s=round(va, 1), test_s=round(te_s, 1),
           train_total_s=round(20 * (tr + va), 1), estimated="yes: 20 x (train + val epoch)", prep_s="", steps=T["train"][0][1],
           auroc="", gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", host=socket.gethostname(),
           notes=f"batch 6, te {te}, st bert; whole process {whole:.0f}s")
if full:
    row.update(epochs_run=EP, train_epoch_s=round(tr_sum / EP, 1), val_epoch_s=round(va_sum / EP, 1), test_s=round(final[1], 1),
               train_total_s=round(tr_sum + va_sum, 1), estimated="no: full run", auroc=auroc,
               notes=f"batch 6, te {te}, st bert; test passes inside training {test_in:.0f}s; whole process {whole:.0f}s")
print("[ok]", row, flush=True)
if not smoke:
    head = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if head:
            w.writeheader()
        w.writerow(row)
