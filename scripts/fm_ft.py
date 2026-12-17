"""Full fine-tuning of a time-series foundation model on Raindrop P12 / P19 / PAM (one split), same 5 splits as ours.

    python scripts/fm_ft.py --dataset P12 --fm mantis --split 1 --tag v100
(mantis / moment: PYTHONPATH=third_party_fm first; unishape: no third_party_fm)
Input: each sensor alone, nearest-resized to 512, forward-filled (as scripts/fm_embed.py). A sensor never observed =
embedding of an all-zero series. Sensor embeddings concatenated (+ static: train-standardized, NaN -> 0) -> official head.
  mantis    MantisV2, full FT: AdamW 2e-4 wd 0.05, batch 256, warm-up 10 epochs + cosine over --epochs; head BatchNorm + Linear
  moment    MOMENT-1-large, full FT: Adam, batch 16, OneCycle to 1e-4, 5 epochs; head Dropout 0.1 + Linear
  unishape  finetune checkpoint: AdamW 1e-3 wd 0.05, scale_len 5, batch 256; head 2-layer MLP (their fc).
            Univariate model: several sensors = OUR adaptation; prototype loss not used; 1 model (paper: 5-model ensemble)
Epochs: mantis / unishape 50 max, patience 10; moment 5. Best epoch on VALIDATION (AUROC; PAM accuracy). Plain cross-entropy.
Test: drop 0 and random fixed sensors hidden 10..50 % (seed = split), test records only, no retraining.
-> results/raindrop_{ds}.csv, method ft_{fm}_{tag}_drop0 / _rdrop10..50. Resumes from --ckpt-dir after an interruption.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CKPT = Path("/ibex/user/zharkyy/fm_ft_ckpt")
CFG = {"mantis": dict(dim=256, bs=256, lr=2e-4, wd=0.05, epochs=50, chunk=512, ck=True),
       "moment": dict(dim=1024, bs=16, lr=1e-4, wd=0.0, epochs=5, chunk=100000, ck=False),  # HF per-layer checkpointing
       "unishape": dict(dim=128, bs=256, lr=1e-3, wd=0.05, epochs=50, chunk=512, ck=True)}


def encoder(fm: str, dev: str) -> nn.Module:
    if fm == "mantis":
        from mantis.architecture import MantisV2
        return MantisV2(device=dev).from_pretrained("paris-noah/MantisV2").to(dev)
    if fm == "unishape":
        from unishape_load import build
        return build("finetune", 5).to(dev)
    from momentfm import MOMENTPipeline
    net = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-large", model_kwargs={
        "task_name": "embedding", "freeze_encoder": False, "freeze_embedder": False, "enable_gradient_checkpointing": True})
    net.init()

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(x_enc=x, input_mask=torch.ones(x.shape[0], x.shape[-1], device=x.device)).embeddings
    e = Enc()
    for p in e.parameters():
        p.requires_grad_(True)
    return e.to(dev)


class Net(nn.Module):
    def __init__(self, fm, C, n_static, n_cls, dev):
        super().__init__()
        c = CFG[fm]
        self.enc, self.dim, self.chunk, self.ck = encoder(fm, dev), c["dim"], c["chunk"], c["ck"]
        d = C * c["dim"] + n_static
        self.head = {"mantis": lambda: nn.Sequential(nn.BatchNorm1d(d), nn.Linear(d, n_cls)),
                     "moment": lambda: nn.Sequential(nn.Dropout(0.1), nn.Linear(d, n_cls)),
                     "unishape": lambda: nn.Sequential(nn.Linear(d, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.1),
                                                       nn.Linear(256, n_cls))}[fm]().to(dev)

    def forward(self, x, has, s):
        B, C, L = x.shape
        idx = has.flatten().nonzero()[:, 0]
        v = torch.cat([x.new_zeros(1, 1, L), x.reshape(B * C, 1, L)[idx]])  # row 0 = never-observed sensor
        z = []
        for i in range(0, len(v), self.chunk):
            w = v[i:i + self.chunk]
            z.append(checkpoint(self.enc, w, use_reentrant=False) if self.ck and self.training and torch.is_grad_enabled()
                     else self.enc(w))
        z = torch.cat(z)
        pos = torch.zeros(B * C, dtype=torch.long, device=x.device)
        pos[idx] = torch.arange(1, len(idx) + 1, device=x.device)
        return self.head(torch.cat([z[pos].reshape(B, C * self.dim), s], 1).float())


def main() -> int:
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score, recall_score,
                                 roc_auc_score)

    from eval_raindrop import drop_sensors, npz_path
    from fm_embed import ffill, resize
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM", "MIMIC3", "EICU"], required=True)
    p.add_argument("--fm", choices=list(CFG), required=True)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--tag", default="v100")
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=0, help="smoke test: N train / val / test records, nothing written")
    a = p.parse_args()
    dev, c, seed = a.device, CFG[a.fm], a.split
    epochs = a.epochs or c["epochs"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    out = ROOT / "results" / f"raindrop_{a.dataset.lower()}.csv"
    base = f"ft_{a.fm}_{a.tag}"
    done = set()
    if not a.limit:
        with open(out, newline="") as f:
            done = {r["method"] for r in csv.DictReader(f) if r["split"] == str(a.split) and r["method"].startswith(base)}
        if f"{base}_rdrop50" in done:
            print("already complete, skip")
            return 0

    d = np.load(npz_path(a.dataset))
    y, S, Xall = d["y"].astype(int), d["static"].astype(np.float32), d["X"].astype(np.float32)
    ids = {q: d[f"s{a.split}_{q}"] for q in ("train", "val", "test")}
    if a.limit:
        rng = np.random.default_rng(0)
        ids = {q: np.concatenate([rng.permutation(v[y[v] == k])[:max(2, a.limit // len(np.unique(y)))] for k in np.unique(y)])
               for q, v in ids.items()}
    n_cls = int(y.max()) + 1
    if S.shape[1]:
        mu, sd = np.nanmean(S[ids["train"]], 0), np.nanstd(S[ids["train"]], 0)
        S = np.nan_to_num((S - mu) / np.where(sd > 0, sd, 1))

    def make(X):
        n, C, L = X.shape
        r = resize(X).reshape(n * C, -1)
        h = np.isfinite(r).any(1)
        r[h] = ffill(r[h])
        r[~h] = 0
        return r.reshape(n, C, -1), h.reshape(n, C)

    Z = {q: make(Xall[ids[q]]) for q in ("train", "val")}
    C = Xall.shape[1]
    if dev == "cuda":
        torch.cuda.init()
    t_load = time.perf_counter()
    net = Net(a.fm, C, S.shape[1], n_cls, dev)
    t_load = time.perf_counter() - t_load
    print(f"{a.dataset} {a.fm} split {a.split}: {sum(q.numel() for q in net.parameters() if q.requires_grad) / 1e6:.1f}M trainable, "
          f"train {len(ids['train'])}, epochs {epochs}, load {t_load:.1f}s", flush=True)

    def predict(X, has, sid):
        net.eval()
        o = []
        with torch.no_grad():
            for i in range(0, len(X), c["bs"]):
                sl = slice(i, i + c["bs"])
                o.append(net(torch.from_numpy(X[sl]).to(dev), torch.from_numpy(has[sl]).to(dev),
                             torch.from_numpy(S[sid[sl]]).to(dev)).softmax(1).cpu().numpy())
        return np.concatenate(o)

    def score(pr, yt):
        return float(roc_auc_score(yt, pr[:, 1])) if n_cls == 2 else float(accuracy_score(yt, pr.argmax(1)))

    params = [q for q in net.parameters() if q.requires_grad]
    opt = (torch.optim.Adam(params, lr=1e-6) if a.fm == "moment" else
           torch.optim.AdamW(params, lr=c["lr"], weight_decay=c["wd"]))
    tr = ids["train"]
    steps = len(tr) // c["bs"] + (len(tr) % c["bs"] > 1)  # a trailing batch of one record cannot be batch-normalized
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c["lr"], total_steps=epochs * steps) if a.fm == "moment" else None
    warm = min(10, max(1, epochs // 5))
    best, best_ep, best_sd, ep0, t_train, hist = -1.0, -1, None, 0, 0.0, []
    ck = CKPT / f"{a.dataset}_{base}_s{a.split}.pt"
    if not a.limit and ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)  # our own file
        net.load_state_dict(st["net"])
        opt.load_state_dict(st["opt"])
        if sched:
            sched.load_state_dict(st["sched"])
        best, best_ep, best_sd, ep0, t_train = st["best"], st["best_ep"], st["best_sd"], st["ep"] + 1, st["t_train"]
        print(f"resumed at epoch {ep0} (best {best:.4f} epoch {best_ep})", flush=True)
    Xtr, Htr = Z["train"]
    rng = np.random.default_rng(1000 * seed + ep0)
    for ep in range(ep0, epochs):
        if a.fm != "moment" and ep - best_ep > a.patience and best_ep >= 0:
            print(f"early stop before epoch {ep}", flush=True)
            break
        t0 = time.perf_counter()
        net.train()
        perm, tot = rng.permutation(len(tr)), 0.0
        for b in range(steps):
            j = perm[b * c["bs"]:(b + 1) * c["bs"]]
            if a.fm == "mantis":  # their adjust_learning_rate: warm-up, then cosine
                st_ = ep * steps + b + 1
                w = warm * steps
                q = st_ / w if st_ < w else 0.5 * (1 + math.cos(math.pi * (st_ - w) / (epochs * steps - w + 1e-15)))
                for g in opt.param_groups:
                    g["lr"] = q * c["lr"]
            loss = nn.functional.cross_entropy(
                net(torch.from_numpy(Xtr[j]).to(dev), torch.from_numpy(Htr[j]).to(dev), torch.from_numpy(S[tr[j]]).to(dev)),
                torch.from_numpy(y[tr[j]]).to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched:
                sched.step()
            tot += loss.item()
            if ep == ep0 and b in (9, 99, 499):
                el = time.perf_counter() - t0
                print(f"  epoch {ep} step {b + 1}/{steps} {el:.0f}s -> {el / (b + 1) * steps / 60:.1f} min/epoch", flush=True)
        pv = predict(*Z["val"], ids["val"])
        v = score(pv, y[ids["val"]])
        t_train += time.perf_counter() - t0
        hist.append(v)
        if v > best:
            best, best_ep = v, ep
            best_sd = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
        print(f"epoch {ep} loss {tot / steps:.4f} val {v:.4f} best {best:.4f}@{best_ep} {time.perf_counter() - t0:.0f}s", flush=True)
        if not math.isfinite(tot):
            raise RuntimeError("non-finite loss")
        if not a.limit:
            CKPT.mkdir(exist_ok=True)
            tmp = ck.with_suffix(".tmp")
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched and sched.state_dict(), best=best,
                            best_ep=best_ep, best_sd=best_sd, ep=ep, t_train=t_train), tmp)
            os.replace(tmp, ck)
    net.load_state_dict(best_sd)
    te, Xte0 = ids["test"], Xall[ids["test"]]
    yt = y[te]
    for r in (0, 10, 20, 30, 40, 50):
        name = f"{base}_{'drop0' if r == 0 else f'rdrop{r}'}"
        if name in done:
            continue
        Xte, gone = drop_sensors(Xte0, a.dataset, r / 100, "random", a.split)
        t0 = time.perf_counter()
        pr = predict(*make(Xte), te)
        if dev == "cuda":
            torch.cuda.synchronize()
        t_pred, pred = time.perf_counter() - t0, pr.argmax(1)
        row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), method=name, split=a.split,
                   n_train=len(tr), n_test=len(te), n_features=C * c["dim"] + S.shape[1],
                   total_time=round(t_load + t_train + t_pred, 1),
                   gpu=torch.cuda.get_device_name(0) if dev == "cuda" else dev, host=socket.gethostname(),
                   accuracy=accuracy_score(yt, pred), precision=precision_score(yt, pred, average="macro", zero_division=0),
                   recall=recall_score(yt, pred, average="macro"), f1=f1_score(yt, pred, average="macro"),
                   notes=f"{a.fm} full fine-tune, batch {c['bs']}, lr {c['lr']}, best epoch {best_ep} of {epochs} (val {best:.4f}); "
                         f"load {t_load:.1f}s train {t_train:.1f}s test-predict {t_pred:.1f}s"
                         + (f" | drop_ratio={r / 100} random fixed sensors {gone}" if gone else ""))
        if n_cls == 2:
            row.update(auroc=roc_auc_score(yt, pr[:, 1]), auprc=average_precision_score(yt, pr[:, 1]))
        print(f"[ok] {a.dataset} {name} split {a.split} " + " ".join(f"{k} {row[k]:.4f}" for k in ("auroc", "auprc", "accuracy", "f1")
              if k in row) + f" train {t_train:.0f}s predict {t_pred:.1f}s", flush=True)
        if not a.limit:
            with open(out, newline="") as f:
                fields = next(csv.reader(f))
            with open(out, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields, extrasaction="ignore").writerow(row)
    if not a.limit:
        ck.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
