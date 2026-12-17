"""Training time of MTM (KDD 2025, github zshhans/MTM, commit 5cc6817) on Raindrop P12 / P19, authors' code and settings.

    python scripts/mtm_time.py --dataset P12 --split 1

Same as their experiments/classification.py (seed 2024, 16-bit mixed, AdamW, plateau schedule, early stop patience 5 on
val AUROC, best checkpoint -> test), only with timing. Data preparation (once per split) is timed separately.
Times per epoch include validation. Row -> results/mtm_timing.csv. timm is used by MTM only for DropPath (stub below).
"""
import argparse
import csv
import os
import shutil
import socket
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path("/ibex/user/zharkyy/third_party_src")
RUN = SRC / "MTM_run"          # raw data links, processed npz, logs, checkpoints (outside the repo)
RAW = {"P12": (ROOT / "data/raindrop_p12/raw/P12data", ["PTdict_list.npy", "arr_outcomes.npy"]),
       "P19": (ROOT / "data/raindrop_p19/raw/P19data", ["PT_dict_list_6.npy", "arr_outcomes_6.npy"])}
sys.path[:0] = [str(SRC / "MTM"), str(SRC / "mtm_pkgs")]

import numpy as np  # noqa: E402
import torch  # noqa: E402


class DropPath(torch.nn.Module):  # timm 1.0 DropPath (stochastic depth per sample)
    def __init__(self, drop_prob=0.0, scale_by_keep=True):
        super().__init__()
        self.drop_prob, self.scale_by_keep = drop_prob, scale_by_keep

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1 - self.drop_prob
        r = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        if keep > 0.0 and self.scale_by_keep:
            r.div_(keep)
        return x * r


_t, _l = types.ModuleType("timm"), types.ModuleType("timm.layers")
_l.DropPath = DropPath
_t.layers = _l
sys.modules["timm"], sys.modules["timm.layers"] = _t, _l

import pytorch_lightning as pl  # noqa: E402
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint  # noqa: E402
from pytorch_lightning.loggers import CSVLogger  # noqa: E402
from config.mtm_clsf_config import MTM_P12, MTM_P19  # noqa: E402
from data_modules.raindrop import RaindropDataModule  # noqa: E402
from tasks.clsf_module import ClassificationModule  # noqa: E402


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Timer(pl.Callback):
    def __init__(self):
        self.t, self.auroc = [], []

    def on_train_start(self, trainer, module):
        sync()
        self.t0 = time.perf_counter()

    def on_train_epoch_end(self, trainer, module):  # after this epoch's validation
        sync()
        self.t.append(time.perf_counter() - self.t0)
        self.auroc.append(float(trainer.callback_metrics.get("val_auroc", float("nan"))))
        print(f"epoch {len(self.t)} elapsed {self.t[-1]:.1f}s val_auroc {self.auroc[-1]:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19"], required=True)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--smoke", action="store_true", help="CPU, 2 epochs x 4 batches, nothing written to results")
    a = p.parse_args()
    torch.backends.cudnn.benchmark = True            # as their main.py
    torch.set_float32_matmul_precision("medium")
    cfg = {"P12": MTM_P12, "P19": MTM_P19}[a.dataset]()

    out = ROOT / "results" / "mtm_timing.csv"
    if out.exists() and not a.smoke:
        with open(out, newline="") as f:
            if any(r["dataset"] == a.dataset and r["split"] == str(a.split) for r in csv.DictReader(f)):
                print("skip (exists)")
                return
    base, files = RAW[a.dataset]
    dp = RUN / f"{a.dataset}data"
    (dp / "processed_data").mkdir(parents=True, exist_ok=True)
    for src, dst in [(base / "processed_data" / f, dp / "processed_data" / f) for f in files] + [(base / "splits", dp / "splits")]:
        if not dst.exists():
            dst.symlink_to(src)

    pl.seed_everything(cfg.seed)
    t0 = time.perf_counter()
    new = not (dp / "processed_data" / f"{a.split}.npz").exists()
    rdm = RaindropDataModule(str(dp), a.split, cfg.batch_size, dataset=cfg.dataset, load=True, emr=cfg.emr, compact=cfg.compact)
    t_prep = time.perf_counter() - t0
    print(f"{a.dataset} split {a.split} train {len(rdm.train_ds)} val {len(rdm.val_ds)} test {len(rdm.test_ds)} "
          f"data {'prepared' if new else 'loaded'} in {t_prep:.0f}s", flush=True)

    model = ClassificationModule(cfg.get_model(), cfg.forward_fn, **dict(cfg))
    n_par = sum(q.numel() for q in model.parameters())
    ck = ModelCheckpoint(monitor=cfg.monitor, save_top_k=1, mode=cfg.mon_mode)
    es = EarlyStopping(monitor=cfg.monitor, mode=cfg.mon_mode, patience=5)
    tm = Timer()
    kw = (dict(accelerator="cpu", devices=1, precision="32-true", max_epochs=2, limit_train_batches=4, limit_val_batches=4,
               limit_test_batches=2) if a.smoke else
          dict(accelerator="gpu", devices=[0], precision="16-mixed", max_epochs=cfg.max_epochs))
    tr = pl.Trainer(callbacks=[ck, es, tm], logger=CSVLogger(str(RUN / "logs"), f"{a.dataset}/{a.split}"),
                    enable_checkpointing=True, gradient_clip_val=cfg.grad_clip_val, enable_progress_bar=False, **kw)
    sync()
    t1 = time.perf_counter()
    tr.fit(model, rdm.train_dataloader(), rdm.val_dataloader())
    sync()
    t_fit = time.perf_counter() - t1
    best = ClassificationModule.load_from_checkpoint(ck.best_model_path, model=cfg.get_model(), forward_fn=cfg.forward_fn)
    sync()
    t2 = time.perf_counter()
    res = tr.test(best, rdm.test_dataloader(), verbose=False)[0]
    sync()
    t_test = time.perf_counter() - t2
    ep = len(tm.t)
    row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), dataset=a.dataset, split=a.split,
               epochs=ep, max_epochs=cfg.max_epochs, best_epoch=int(np.argmax(tm.auroc)) + 1,
               prep_s=round(t_prep, 1) if new else "", epoch1_s=round(tm.t[0], 1),
               epoch10_s=round(tm.t[9], 1) if ep >= 10 else "", train_s=round(t_fit, 1),
               full_epochs_est_s=round(t_fit / ep * cfg.max_epochs, 1), test_s=round(t_test, 1),
               total_s=round(t_fit + t_test, 1), auroc=res["test_auroc"], auprc=res["test_auprc"], params=n_par,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", host=socket.gethostname(),
               cpus=os.environ.get("SLURM_CPUS_PER_TASK", ""))
    if not a.smoke:
        head = not out.exists()
        with open(out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if head:
                w.writeheader()
            w.writerow(row)
    print("[ok]", row, flush=True)
    if a.smoke:
        shutil.rmtree(RUN / "logs", ignore_errors=True)


if __name__ == "__main__":
    main()
