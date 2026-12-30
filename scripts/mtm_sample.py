"""Small-train test of MTM (KDD 2025, authors' code and settings), same subsets as ours (scripts/subsets.py).

    python scripts/mtm_sample.py --dataset P12 --split 1 --frac 0.05

MTM's processed split (MTM_run/{ds}data/processed_data/{split}.npz, as in mtm_drop.py) keeps the Raindrop train order
minus records of length <= 1 (P12 / P19), checked to match our arrays. Our subset patients are mapped onto it (the few
length <= 1 ones are simply absent, as in MTM's full runs). MTM's per-channel and static normalisation is affine, so it
is re-done with the SUBSET's statistics (train, val and test), as if only the subset existed. Validation set kept
full (early stopping), test unchanged. Training as mtm_drop.py (authors' config, seed, 16-bit mixed, AdamW,
early stop patience 5 on their monitored metric, best checkpoint). One row per draw -> results/sample_raindrop.csv
(method mtm). 100 % = the earlier mtm_v100_drop0 rows.
MIMIC3 / EICU: MTM's processed npz = our arrays in our train order (mtm_drop.icu_npz, authors' P12 settings as MTM_ICU),
so positions map 1:1; re-normalised on the subset as above (static age / height / weight; missing static was set to 0
= full-train mean there and is left as is). --draw runs one draw only (several draws in parallel on one GPU).
"""
import argparse
import csv
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import mtm_time  # noqa: E402,F401  (timm stub, MTM on sys.path)
from mtm_time import RUN, sync  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import pytorch_lightning as pl  # noqa: E402
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint  # noqa: E402
from pytorch_lightning.loggers import CSVLogger  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from config.mtm_clsf_config import MTM_P12, MTM_P19, MTM_PAM  # noqa: E402
from data_modules.raindrop import EPS, RaindropDataModule, RaindropDataset  # noqa: E402
from tasks.clsf_module import ClassificationModule  # noqa: E402

from subsets import DRAWS, stratified_subset, train_subset  # noqa: E402
from eval_sample import FIELDS, OUT  # noqa: E402
from mtm_drop import MTM_ICU, icu_npz  # noqa: E402

NUM_STAT = {"P12": [0, 3, 8], "P19": [0, 2, 3, 4, 5], "MIMIC3": [0, 2, 3], "EICU": [0, 2, 3]}  # MTM's _norm_stat numerical columns
PT = {"P12": "PTdict_list.npy", "P19": "PT_dict_list_6.npy"}


def mtm_positions(ds, split, pos):
    """Our train positions -> positions in MTM's train arrays (records of length <= 1 dropped there)."""
    from eval_raindrop import npz_path
    tr = np.load(npz_path(ds))[f"s{split}_train"]
    if ds in ("PAM", "MIMIC3", "EICU"):
        return pos, len(tr), pos
    P = np.load(RUN / f"{ds}data" / "processed_data" / PT[ds], allow_pickle=True)  # MTM's own input file
    keep = np.array([P[i]["length"] > 1 for i in tr])
    rank = np.cumsum(keep) - 1
    kept = pos[keep[pos]]
    return rank[kept], int(keep.sum()), kept


class StepModule(ClassificationModule):
    """Authors' module; the plateau LR schedule is stepped by PlateauOnVal after each validation, not per epoch."""
    def configure_optimizers(self):
        cfg = super().configure_optimizers()
        cfg["lr_scheduler"].update(interval="step", frequency=10 ** 12)  # never automatic
        return cfg


class PlateauOnVal(pl.Callback):
    def __init__(self, monitor):
        self.monitor = monitor

    def on_validation_end(self, trainer, pl_module):
        if not trainer.sanity_checking and self.monitor in trainer.callback_metrics:
            trainer.lr_scheduler_configs[0].scheduler.step(trainer.callback_metrics[self.monitor])


def renorm(x_tr, parts):
    m = np.nanmean(x_tr, axis=(0, 1))
    s = EPS + np.nanstd(x_tr, axis=(0, 1))
    return [(x - m) / s for x in [x_tr] + parts]


def main():
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score, recall_score,
                                 roc_auc_score)
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM", "MIMIC3", "EICU"], required=True)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--frac", type=float, required=True)
    p.add_argument("--draws", type=int, default=DRAWS)
    p.add_argument("--draw", type=int, default=-1, help="run only this draw (default: all)")
    p.add_argument("--val-sub", action="store_true",
                   help="cut the validation set by the same share (stratified, own seed): keeps 8:1 train:val; "
                        "test stays full. Method mtm_val81")
    p.add_argument("--step-budget", action="store_true",
                   help="same step budget as 100 %%: one 'epoch' = steps of a full-data epoch (n_full // batch); "
                        "validate, early-stop (patience 5) and step the plateau LR after each such block; "
                        "max steps = full-data steps x authors' max_epochs. Method suffix _steps")
    p.add_argument("--smoke", action="store_true", help="CPU, 1 epoch x 4 batches, nothing written")
    a = p.parse_args()
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("medium")
    ds = a.dataset
    cfg = {"P12": MTM_P12, "P19": MTM_P19, "PAM": MTM_PAM, "MIMIC3": MTM_ICU, "EICU": MTM_ICU}[ds]()
    if ds in ("MIMIC3", "EICU"):
        cfg.dataset = ds
        icu_npz(ds, a.split, RUN / f"{ds}data")
    from eval_raindrop import npz_path
    d = np.load(npz_path(ds))
    ytr_ours = d["y"][d[f"s{a.split}_train"]].astype(int)

    name = ("mtm_val81" if a.val_sub else "mtm") + ("_steps" if a.step_budget else "")
    done = set()
    if OUT.exists():
        with open(OUT, newline="") as f:
            done = {(r["dataset"], r["split"], r["method"], r["frac"], r["draw"]) for r in csv.DictReader(f)}
    for dr in ([a.draw] if a.draw >= 0 else range(a.draws)):
        if (ds, str(a.split), name, str(a.frac), str(dr)) in done and not a.smoke:
            print(f"skip draw {dr} (exists)")
            continue
        rdm = RaindropDataModule(str(RUN / f"{ds}data"), a.split, cfg.batch_size, dataset=cfg.dataset, load=True,
                                 emr=cfg.emr, compact=cfg.compact)
        full = rdm.train_ds
        pos = train_subset(ytr_ours, a.split, a.frac, dr)
        sub, n_mtm, kept = mtm_positions(ds, a.split, pos)
        assert n_mtm == len(full.y), (n_mtm, len(full.y))
        assert (np.asarray(full.y)[sub].astype(int) == ytr_ours[kept]).all(), "MTM / our train order differ"
        vy = np.asarray(rdm.val_ds.y).astype(int)
        vsub = (stratified_subset(vy, a.frac, np.random.default_rng(500_000 + 1000 * a.split + 10 * dr +
                                                                    round(100 * a.frac)))
                if a.val_sub else np.arange(len(vy)))
        xs = renorm(full.x[sub], [rdm.val_ds.x[vsub], rdm.test_ds.x])
        st = [None] * 3
        if full.stat is not None:
            st = [np.array(full.stat[sub]), np.array(rdm.val_ds.stat[vsub]), np.array(rdm.test_ds.stat)]
            if ds in NUM_STAT:
                c = NUM_STAT[ds]
                mu, sd = st[0][:, c].mean(0), st[0][:, c].std(0)
                for s_ in st:
                    s_[:, c] = (s_[:, c] - mu) / (sd + EPS)
        pl.seed_everything(cfg.seed)
        rdm.train_ds = RaindropDataset(xs[0], np.asarray(full.y)[sub], st[0])
        rdm.val_ds = RaindropDataset(xs[1], vy[vsub], st[1])
        rdm.test_ds = RaindropDataset(xs[2], rdm.test_ds.y, st[2])
        print(f"{ds} split {a.split} frac {a.frac} draw {dr}: train {len(rdm.train_ds)} (of {len(full.y)}) "
              f"val {len(rdm.val_ds)} test {len(rdm.test_ds)}", flush=True)

        ck = ModelCheckpoint(monitor=cfg.monitor, save_top_k=1, mode=cfg.mon_mode)
        es = EarlyStopping(monitor=cfg.monitor, mode=cfg.mon_mode, patience=5)
        cbs = [ck, es]
        if a.step_budget:
            V = 2 if a.smoke else len(full.y) // cfg.batch_size  # steps of one full-data epoch (drop_last)
            model = StepModule(cfg.get_model(), cfg.forward_fn, **dict(cfg))
            cbs.append(PlateauOnVal(cfg.monitor))
            kw = dict(max_epochs=-1, max_steps=V * (3 if a.smoke else cfg.max_epochs), val_check_interval=V,
                      check_val_every_n_epoch=None)
            print(f"step budget: validate every {V} steps, max {kw['max_steps']} steps", flush=True)
        else:
            model = ClassificationModule(cfg.get_model(), cfg.forward_fn, **dict(cfg))
            kw = dict(max_epochs=1 if a.smoke else cfg.max_epochs)
        kw.update(dict(accelerator="cpu", devices=1, precision="32-true", limit_val_batches=4) if a.smoke else
                  dict(accelerator="gpu", devices=[0], precision="16-mixed"))
        if a.smoke and not a.step_budget:
            kw["limit_train_batches"] = 4
        trn = pl.Trainer(callbacks=cbs,
                         logger=CSVLogger(str(RUN / ("logs_smoke" if a.smoke else "logs_sample")),
                                          f"{ds}/{a.split}/f{a.frac}_d{dr}"),
                         enable_checkpointing=True, gradient_clip_val=cfg.grad_clip_val, enable_progress_bar=False,
                         **kw)
        sync()
        t0 = time.perf_counter()
        trn.fit(model, rdm.train_dataloader(), rdm.val_dataloader())
        sync()
        t_fit = time.perf_counter() - t0
        dev = "cuda" if torch.cuda.is_available() and not a.smoke else "cpu"
        best = ClassificationModule.load_from_checkpoint(ck.best_model_path, model=cfg.get_model(),
                                                         forward_fn=cfg.forward_fn, map_location=dev).to(dev).eval()
        tds = rdm.test_ds
        yte = np.asarray(tds.y).astype(int)
        dl = DataLoader(tds, 256, shuffle=False, num_workers=4, collate_fn=rdm.collation)
        logits = []
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            for batch in dl:
                batch = [b.to(dev) if torch.is_tensor(b) else b for b in batch]
                yp, _ = cfg.forward_fn(best.model, batch)
                logits.append(yp.float().cpu())
        lg = torch.cat(logits)
        bad = ~torch.isfinite(lg).all(1)
        if cfg.num_cls == 2:
            score = lg[:, 1].sigmoid().numpy()
            proba = np.stack([1 - score, score], 1)
            pred = (lg[:, 1] > lg[:, 0]).numpy().astype(int)
        else:
            proba = lg.softmax(1).numpy()
            pred = lg.argmax(1).numpy()
        proba[bad.numpy()] = 1.0 / proba.shape[1]
        row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), dataset=ds, split=a.split,
                   method=name, frac=a.frac, draw=dr, n_ctx=len(sub), accuracy=accuracy_score(yte, pred),
                   precision=precision_score(yte, pred, average="macro", zero_division=0),
                   recall=recall_score(yte, pred, average="macro"), f1=f1_score(yte, pred, average="macro"),
                   n_test=len(yte), time=round(t_fit, 1),
                   gpu=torch.cuda.get_device_name(0) if dev == "cuda" else dev, host=socket.gethostname())
        if cfg.num_cls == 2:
            row.update(auroc=roc_auc_score(yte, proba[:, 1]), auprc=average_precision_score(yte, proba[:, 1]))
        print(f"[ok] {ds} s{a.split} {name} frac {a.frac} draw {dr} n_ctx {len(sub)} epochs {trn.current_epoch} steps {trn.global_step} " +
              " ".join(f"{k} {row[k]:.4f}" for k in ("auroc", "auprc", "accuracy", "f1") if k in row) +
              f" train {t_fit:.0f}s bad {int(bad.sum())}", flush=True)
        if not a.smoke:
            new = not OUT.exists()
            with open(OUT, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerow(row)


if __name__ == "__main__":
    main()
