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
KGS / TS2C (non-health, scripts/prep_{kgs,ts2c}.py): our arrays in MTM's format as for MIMIC3 / EICU (same train /
test rows as every other method). KGS: authors' P12 settings (binary), 1 channel, static oil / gas flag (0 / 1, not
standardized), own val rows; hidden test MONTHS 10..50 % (eval_raindrop.drop_obs, seed = split) -> mtm_{tag}_odropNN.
TS2C: authors' PAM settings (multi-class), 9 bands, 16 classes, no static; the npz has no val rows, so val = up to 200
pixels per class from training-tile pixels not in this split's train sample (seed = split; test tile never used);
hidden bands as for the other methods (round(q * 9), q = 0.1 .. 0.4 and 0.51 -> 1..5 bands) -> mtm_{tag}_rdropNN.
BBZ (Backblaze drives, scripts/prep_bbz.py): authors' P12 settings (binary), 12 SMART channels, static capacity
(standardized on train), same 30k train rows as ours, own val rows; hidden test DAYS as KGS -> mtm_{tag}_odropNN.
--full-train: all train rows (s{k}_trainfull), own npz / logs (BBZfull), tag gets _full -> mtm_{tag}_full_{...}.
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


class MTM_KGS(MTM_P12):  # authors' P12 settings (binary), Kansas leases
    num_chn = 1
    d_static = 1


class MTM_BBZ(MTM_P12):  # authors' P12 settings (binary), Backblaze drives
    num_chn = 12
    d_static = 1


class MTM_TS2C(MTM_PAM):  # authors' PAM settings (multi-class), TimeSen2Crop
    num_chn = 9
    num_cls = 16
    d_static = 0


def ratio_of(ds, r):
    """hidden share for level r %: TS2C 50 % = 0.51 (round(0.5 * 9) = 4 in Python; 0.51 -> 5 bands, as our runs)."""
    return 0.51 if ds == "TS2C" and r == 50 else r / 100


def sfx(ds, r):
    return "drop0" if r == 0 else f"{'odrop' if ds in ('KGS', 'BBZ') else 'rdrop'}{r}"


def nonhealth_npz(ds, split, dp, full=False):
    """KGS / TS2C arrays -> MTM processed npz for one split (see top), float32, channels standardized on train."""
    from eval_raindrop import npz_path
    f = dp / "processed_data" / f"{split}.npz"
    if f.exists():
        return
    d = np.load(npz_path("TS2CF" if ds == "TS2C" and full else ds))
    y = d["y"].astype(np.int64)
    tr, va, te = (d[f"s{split}_{k}"] for k in ("trainfull" if full and ds != "TS2C" else "train", "val", "test"))
    if ds == "TS2C" and full:  # all train-tile pixels are train; val = the dataset's own val tile 33TWN (all pixels)
        assert len(va) > 0
    elif ds == "TS2C":
        assert len(va) == 0
        rng = np.random.default_rng(split)
        pool = np.setdiff1d(np.flatnonzero(d["tile"] != d["tile"][te[0]]), tr)
        va = np.sort(np.concatenate([rng.permutation(pool[y[pool] == k])[:200] for k in np.unique(y)]))
        assert not set(va) & set(tr) and not set(va) & set(te)
    X = d["X"]
    keep = np.concatenate([tr, va, te])
    Xk = np.transpose(X[keep], (0, 2, 1)).astype(np.float32)                    # (n, T, C)
    ntr, nva = len(tr), len(va)
    mu = np.nanmean(Xk[:ntr], axis=(0, 1))
    sd = 1e-8 + np.nanstd(Xk[:ntr], axis=(0, 1))
    Xk = ((Xk - mu) / sd).astype(np.float32)
    parts = dict(train=slice(0, ntr), val=slice(ntr, ntr + nva), test=slice(ntr + nva, None))
    out = {}
    for k, sl in parts.items():
        out[f"{k}_x"], out[f"{k}_y"] = Xk[sl], y[keep][sl]
        if d["static"].shape[1]:
            out[f"{k}_stat"] = d["static"][keep][sl].astype(np.float64)
    if ds == "BBZ":  # capacity TB: numeric -> standardized on train
        smu, ssd = out["train_stat"].mean(0), out["train_stat"].std(0) + 1e-8
        for k in parts:
            out[f"{k}_stat"] = (out[f"{k}_stat"] - smu) / ssd
    (dp / "processed_data").mkdir(parents=True, exist_ok=True)
    np.savez(f, **out)
    print(f"{ds} split {split}: npz train {ntr} val {nva} test {len(te)} -> {f}", flush=True)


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
    from eval_raindrop import drop_obs, drop_sensors
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score, recall_score,
                                 roc_auc_score)
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM", "MIMIC3", "EICU", "KGS", "TS2C", "BBZ"], required=True)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--tag", default="v100")
    p.add_argument("--full-train", action="store_true", help="BBZ: all train rows (s{k}_trainfull); TS2C: all 822,843 train pixels + val tile 33TWN (ts2c_full.npz)")
    p.add_argument("--smoke", action="store_true", help="CPU, 1 epoch x 4 batches, --smoke-n test records, nothing written")
    p.add_argument("--smoke-n", type=int, default=200, help="smoke test records (0 = all)")
    p.add_argument("--run-suffix", default="", help="own npz / log folder (two copies of one run on different GPUs)")
    p.add_argument("--levels", default="0,10,20,30,40,50", help="hidden %% levels to test (e.g. 0 = no discarding)")
    a = p.parse_args()
    levels = [int(r) for r in a.levels.split(",")]
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("medium")
    ds = a.dataset
    if a.full_train:
        a.tag += "_full"
    run_ds = ds + ("full" if a.full_train else "") + a.run_suffix  # npz / log folder name
    cfg = {"P12": MTM_P12, "P19": MTM_P19, "PAM": MTM_PAM, "MIMIC3": MTM_ICU, "EICU": MTM_ICU, "KGS": MTM_KGS,
           "TS2C": MTM_TS2C, "BBZ": MTM_BBZ}[ds]()
    if ds in ("MIMIC3", "EICU", "KGS", "TS2C", "BBZ"):
        cfg.dataset = ds
    out = ROOT / "results" / f"raindrop_{ds.lower()}.csv"
    with open(out, newline="") as f:
        rows = list(csv.reader(f))
    fields, done = rows[0], {(r[1], r[2]) for r in rows[1:] if len(r) > 2}
    if not a.smoke and all((f"mtm_{a.tag}_{sfx(ds, r)}", str(a.split)) in done for r in levels):
        print("skip (exists)")
        return

    dp = RUN / f"{run_ds}data"
    (dp / "processed_data").mkdir(parents=True, exist_ok=True)
    if ds == "PAM":
        for src, dst in [(PAM_RAW / "processed_data" / f, dp / "processed_data" / f)
                         for f in ("PTdict_list.npy", "arr_outcomes.npy")] + [(PAM_RAW / "splits", dp / "splits")]:
            if not dst.exists():
                dst.symlink_to(src)
    elif ds in ("MIMIC3", "EICU"):
        icu_npz(ds, a.split, dp)
    elif ds in ("KGS", "TS2C", "BBZ"):
        nonhealth_npz(ds, a.split, dp, a.full_train)
    pl.seed_everything(cfg.seed)
    rdm = RaindropDataModule(str(dp), a.split, cfg.batch_size, dataset=cfg.dataset, load=True, emr=cfg.emr,
                             compact=cfg.compact)
    print(f"{ds} split {a.split} train {len(rdm.train_ds)} val {len(rdm.val_ds)} test {len(rdm.test_ds)}", flush=True)

    logdir = RUN / "logs" / run_ds / str(a.split)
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
                                                             f"{run_ds}/{a.split}"),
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
    for r in levels:
        X = np.array(Xte, dtype=np.float64)
        gone, miss = [], ""
        if ds in ("KGS", "BBZ"):
            m0 = np.isnan(X).mean()
            X = drop_obs(X.transpose(0, 2, 1), r / 100, a.split).transpose(0, 2, 1).copy()
            miss = f" | drop_obs={r / 100} test only, test missing {m0:.3f} -> {np.isnan(X).mean():.3f}" if r else ""
        else:
            gone = drop_sensors(np.zeros((1, V, 1)), ds, ratio_of(ds, r), "random", a.split)[1]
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
                   method=f"mtm_{a.tag}_{sfx(ds, r)}", split=a.split,
                   accuracy=accuracy_score(yte, pred), precision=precision_score(yte, pred, average="macro", zero_division=0),
                   recall=recall_score(yte, pred, average="macro"), f1=f1_score(yte, pred, average="macro"),
                   n_train=len(rdm.train_ds), n_test=len(yte), n_features="", total_time=round(t_fit + t_te, 1),
                   gpu=torch.cuda.get_device_name(0) if dev == "cuda" else dev, host=socket.gethostname(),
                   notes=(f"MTM authors' code, {'trained here' if trained else 'checkpoint of mtm_time.py'} "
                          f"({type(cfg).__name__} settings), {Path(best_path).name}; train {t_fit:.0f}s test {t_te:.1f}s"
                          + (f"; {n_bad} records with non-finite output -> uniform" if n_bad else "")
                          + (f" | drop_ratio={ratio_of(ds, r)} random fixed sensors {gone}" if gone else "") + miss))
        if cfg.num_cls == 2:
            row.update(auroc=roc_auc_score(yte, proba[:, 1]), auprc=average_precision_score(yte, proba[:, 1]))
        print(f"[ok] {ds} {row['method']} split {a.split} " + " ".join(f"{k} {row[k]:.4f}" for k in
              ("auroc", "auprc", "accuracy", "f1") if k in row) + f" test {t_te:.1f}s bad {n_bad}", flush=True)
        if not a.smoke and (row["method"], str(a.split)) not in done:
            with open(out, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields, extrasaction="ignore").writerow(row)


if __name__ == "__main__":
    main()
