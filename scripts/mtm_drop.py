"""Hidden-sensor test of MTM (KDD 2025, github zshhans/MTM, commit 5cc6817), authors' code and settings.

    python scripts/mtm_drop.py --dataset P12 --split 1 --tag v100

P12 / P19: the best checkpoints of scripts/mtm_time.py (MTM_run/logs/{ds}/{split}) are loaded, no training.
PAM: trained here with the authors' MTM_PAM settings (their data pipeline, Raindrop splits).
MIMIC3 / EICU (no authors' settings): our arrays (data/{mimic3,eicu}/*_ihm.npz, own 80/10/10 splits, 48 hourly bins,
17 sensors, static age / male / height / weight) written in MTM's processed format: (n, 48, 17), each sensor standardized
with train mean / std (as their _norm_arr); static age / height / weight standardized on train, missing static -> 0
(= train mean); trained with the authors' P12 settings (also 48 h ICU mortality), num_chn 17, d_static 4.
Training as their experiments/classification.py (seed 2024, 16-bit mixed, AdamW, plateau schedule, early stop
patience 5 on the monitored validation metric, best checkpoint). Test: drop 0 and random fixed sensors hidden 10..50 %
(eval_raindrop.drop_sensors 'random', seed = split, the same sets as every other method), test records only, hidden
sensor -> NaN (MTM's own missing marker). Scores as their test_step (binary: sigmoid of logit 1; PAM: softmax).
-> results/raindrop_{ds}.csv, method mtm_{tag}_{drop0|rdropNN}.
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
import mtm_time  # noqa: E402  (timm stub, MTM on sys.path)
from mtm_time import RUN, sync  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import pytorch_lightning as pl  # noqa: E402
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint  # noqa: E402
from pytorch_lightning.loggers import CSVLogger  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from config.mtm_clsf_config import MTM_P12, MTM_P19, MTM_PAM  # noqa: E402
from data_modules.raindrop import RaindropDataModule, RaindropDataset  # noqa: E402
from tasks.clsf_module import ClassificationModule  # noqa: E402

LEVELS = [0, 10, 20, 30, 40, 50]
PAM_RAW = ROOT / "data/raindrop_pam/raw/PAMAP2data"


class MTM_ICU(MTM_P12):  # authors' P12 settings, our MIMIC-III / eICU arrays
    num_chn = 17
    d_static = 4


def icu_npz(ds, split, dp):
    """Our ICU arrays -> MTM processed npz for one split (see top)."""
    from eval_raindrop import npz_path
    f = dp / "processed_data" / f"{split}.npz"
    if f.exists():
        return
    d = np.load(npz_path(ds))
    X = np.transpose(d["X"].astype(np.float64), (0, 2, 1))          # (n, 48, 17)
    S, y = d["static"].astype(np.float64), d["y"].astype(np.int64)
    tr, va, te = (d[f"s{split}_{k}"] for k in ("train", "val", "test"))
    mu, sd = np.nanmean(X[tr], axis=(0, 1)), 1e-8 + np.nanstd(X[tr], axis=(0, 1))
    X = (X - mu) / sd
    num = [0, 2, 3]                                                  # age, height, weight (male stays 0 / 1)
    smu, ssd = np.nanmean(S[tr][:, num], 0), np.nanstd(S[tr][:, num], 0) + 1e-8
    S[:, num] = (S[:, num] - smu) / ssd
    S = np.nan_to_num(S, nan=0.0)
    (dp / "processed_data").mkdir(parents=True, exist_ok=True)
    np.savez(f, train_x=X[tr], train_y=y[tr], train_stat=S[tr], val_x=X[va], val_y=y[va], val_stat=S[va],
             test_x=X[te], test_y=y[te], test_stat=S[te])


def main():
    from eval_raindrop import drop_sensors
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score, recall_score,
                                 roc_auc_score)
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM", "MIMIC3", "EICU"], required=True)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--tag", default="v100")
    p.add_argument("--smoke", action="store_true", help="CPU, 1 epoch x 4 batches, --smoke-n test records, nothing written")
    p.add_argument("--smoke-n", type=int, default=200, help="smoke test records (0 = all)")
    p.add_argument("--levels", default="0,10,20,30,40,50", help="smoke only")
    a = p.parse_args()
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("medium")
    ds = a.dataset
    cfg = {"P12": MTM_P12, "P19": MTM_P19, "PAM": MTM_PAM, "MIMIC3": MTM_ICU, "EICU": MTM_ICU}[ds]()
    if ds in ("MIMIC3", "EICU"):
        cfg.dataset = ds
    out = ROOT / "results" / f"raindrop_{ds.lower()}.csv"
    with open(out, newline="") as f:
        rows = list(csv.reader(f))
    fields, done = rows[0], {(r[1], r[2]) for r in rows[1:] if len(r) > 2}
    if not a.smoke and all((f"mtm_{a.tag}_{'drop0' if r == 0 else f'rdrop{r}'}", str(a.split)) in done for r in LEVELS):
        print("skip (exists)")
        return

    dp = RUN / f"{ds}data"
    (dp / "processed_data").mkdir(parents=True, exist_ok=True)
    if ds == "PAM":
        for src, dst in [(PAM_RAW / "processed_data" / f, dp / "processed_data" / f)
                         for f in ("PTdict_list.npy", "arr_outcomes.npy")] + [(PAM_RAW / "splits", dp / "splits")]:
            if not dst.exists():
                dst.symlink_to(src)
    elif ds in ("MIMIC3", "EICU"):
        icu_npz(ds, a.split, dp)
    pl.seed_everything(cfg.seed)
    rdm = RaindropDataModule(str(dp), a.split, cfg.batch_size, dataset=cfg.dataset, load=True, emr=cfg.emr,
                             compact=cfg.compact)
    print(f"{ds} split {a.split} train {len(rdm.train_ds)} val {len(rdm.val_ds)} test {len(rdm.test_ds)}", flush=True)

    logdir = RUN / "logs" / ds / str(a.split)
    cks = sorted(logdir.glob("version_*/checkpoints/*.ckpt"))
    t_fit, trained = 0.0, False
    if cks:
        best_path = cks[-1]
        print(f"checkpoint {best_path}", flush=True)
    else:
        if ds in ("P12", "P19"):
            raise SystemExit(f"no checkpoint in {logdir} (run scripts/mtm_time.py first)")
        model = ClassificationModule(cfg.get_model(), cfg.forward_fn, **dict(cfg))
        ck = ModelCheckpoint(monitor=cfg.monitor, save_top_k=1, mode=cfg.mon_mode)
        es = EarlyStopping(monitor=cfg.monitor, mode=cfg.mon_mode, patience=5)
        kw = (dict(accelerator="cpu", devices=1, precision="32-true", max_epochs=1, limit_train_batches=4,
                   limit_val_batches=4) if a.smoke else
              dict(accelerator="gpu", devices=[0], precision="16-mixed", max_epochs=cfg.max_epochs))
        tr = pl.Trainer(callbacks=[ck, es], logger=CSVLogger(str(RUN / ("logs_smoke" if a.smoke else "logs")),
                                                             f"{ds}/{a.split}"),
                        enable_checkpointing=True, gradient_clip_val=cfg.grad_clip_val, enable_progress_bar=False, **kw)
        sync()
        t0 = time.perf_counter()
        tr.fit(model, rdm.train_dataloader(), rdm.val_dataloader())
        sync()
        t_fit, trained = time.perf_counter() - t0, True
        best_path = ck.best_model_path
        print(f"trained {tr.current_epoch} epochs in {t_fit:.0f}s, best {best_path}", flush=True)
    dev = "cuda" if torch.cuda.is_available() and not a.smoke else "cpu"
    best = ClassificationModule.load_from_checkpoint(best_path, model=cfg.get_model(), forward_fn=cfg.forward_fn,
                                                     map_location=dev).to(dev).eval()

    tds = rdm.test_ds
    Xte, yte, Ste = tds.x, np.asarray(tds.y).astype(int), tds.stat
    if a.smoke and a.smoke_n:
        Xte, yte, Ste = Xte[:a.smoke_n], yte[:a.smoke_n], None if Ste is None else Ste[:a.smoke_n]
    V = Xte.shape[2]
    for r in (map(int, a.levels.split(",")) if a.smoke else LEVELS):
        gone = drop_sensors(np.zeros((1, V, 1)), ds, r / 100, "random", a.split)[1]
        X = np.array(Xte, dtype=np.float64)
        if gone:
            X[:, :, gone] = np.nan
        dl = DataLoader(RaindropDataset(X, yte, Ste), 256, shuffle=False, num_workers=4, collate_fn=rdm.collation)
        sync()
        t0 = time.perf_counter()
        logits = []
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            for batch in dl:
                batch = [b.to(dev) if torch.is_tensor(b) else b for b in batch]
                yp, _ = cfg.forward_fn(best.model, batch)
                logits.append(yp.float().cpu())
        sync()
        t_te = time.perf_counter() - t0
        lg = torch.cat(logits)
        n_bad = int((~torch.isfinite(lg)).any(1).sum())
        if cfg.num_cls == 2:
            score = lg[:, 1].sigmoid().numpy()
            proba = np.stack([1 - score, score], 1)
        else:
            proba = lg.softmax(1).numpy()
        if n_bad:
            proba[~np.isfinite(proba).all(1)] = 1.0 / proba.shape[1]
        pred = lg.argmax(1).numpy() if cfg.num_cls > 2 else (lg[:, 1] > lg[:, 0]).numpy().astype(int)
        row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   method=f"mtm_{a.tag}_{'drop0' if r == 0 else f'rdrop{r}'}", split=a.split,
                   accuracy=accuracy_score(yte, pred), precision=precision_score(yte, pred, average="macro", zero_division=0),
                   recall=recall_score(yte, pred, average="macro"), f1=f1_score(yte, pred, average="macro"),
                   n_train=len(rdm.train_ds), n_test=len(yte), n_features="", total_time=round(t_fit + t_te, 1),
                   gpu=torch.cuda.get_device_name(0) if dev == "cuda" else dev, host=socket.gethostname(),
                   notes=(f"MTM authors' code, {'trained here' if trained else 'checkpoint of mtm_time.py'} "
                          f"({type(cfg).__name__} settings), {Path(best_path).name}; train {t_fit:.0f}s test {t_te:.1f}s"
                          + (f"; {n_bad} records with non-finite output -> uniform" if n_bad else "")
                          + (f" | drop_ratio={r / 100} random fixed sensors {gone}" if gone else "")))
        if cfg.num_cls == 2:
            row.update(auroc=roc_auc_score(yte, proba[:, 1]), auprc=average_precision_score(yte, proba[:, 1]))
        print(f"[ok] {ds} {row['method']} split {a.split} " + " ".join(f"{k} {row[k]:.4f}" for k in
              ("auroc", "auprc", "accuracy", "f1") if k in row) + f" test {t_te:.1f}s bad {n_bad}", flush=True)
        if not a.smoke and (row["method"], str(a.split)) not in done:
            with open(out, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields, extrasaction="ignore").writerow(row)


if __name__ == "__main__":
    main()
