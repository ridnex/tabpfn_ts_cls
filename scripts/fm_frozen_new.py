"""Training-free runs on Raindrop P12 / P19 / PAM (one split per process), timed end to end: TIC-FM, frozen UniShape.

    python scripts/fm_frozen_new.py --dataset P12 --fm ticfm --split 1 --tag a100
    python scripts/fm_frozen_new.py --dataset P12 --fm unishape --split 1 --tag a100
Input as scripts/fm_embed.py: each sensor alone, nearest-resized to 512, forward-filled; never observed = all-zero series.
  ticfm     TIC-FM (arXiv 2602.00620) released checkpoint, mode 'direct', sum_embed: each sensor encoded, embeddings
            summed, adapter, in-context prediction (training records = context, no training). No static input.
            Two rows: context = all training records (if it fits; else halved until it fits, in notes) and 128 (its default)
  unishape  zeroshot checkpoint, 128-d per sensor, concatenated -> standardize + PCA 500 (train) + static, then
            lr / tabpfn (TabPFN-3, all columns, default 8 estimators) / rf (200 trees, their zero-shot classifier)
Test: drop 0 and random fixed sensors hidden 10..50 % (seed = split), test records only. total_time = model load + encode
train + test records + fit / predict (drop 0 row: everything; rdrop rows: test encode + predict only is in notes).
KGS / TS2C (non-health): KGS hides random test MONTHS 10..50 % (eval_raindrop.drop_obs, seed = split, re-encoded)
-> *_odropNN; TS2C hides fixed bands as our runs (q = 0.1 .. 0.4 and 0.51 -> 1..5 of 9); a hidden band is an all-NaN
series = the zero-series embedding, so its embedding is swapped in on the drop-0 test embeddings (exact, no re-encode).
-> results/raindrop_{ds}.csv, methods {ticfm_all, ticfm_128, unishape_lr, unishape_tabpfn, unishape_rf}_{tag}_{drop0|rdropNN}
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
TIC = Path("/ibex/user/zharkyy/third_party_src/TIC-FM")
TIC_CK = Path("/ibex/user/zharkyy/third_party_src/ckpt_ticfm")


def load_ticfm(dev):
    import types
    tb = types.ModuleType("torch.utils.tensorboard")  # imported by their trainer (unused here), not installed
    tb.SummaryWriter = object
    sys.modules.setdefault("torch.utils.tensorboard", tb)
    spec = importlib.util.spec_from_file_location("ticfm_eval", TIC / "scripts" / "eval_TSEncoder_orion_icl_classifier_ucr_full.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    hp = json.load(open(TIC_CK / "TSEncoder_orion_icl_model_hparamsv1.0.json"))
    te, ad = hp["tsencoder"], hp["adapter"]
    enc = m.build_TSEncoder(tsencoder_checkpoint=None, device=dev, hidden_dim=te["hidden_dim"], seq_len=te["seq_len"])
    adp = m.TokenMLPAdapter(tsencoder_dim=te["tsencoder_dim"], icl_dim=ad["icl_dim"], hidden_dim=ad["hidden_dim"],
                            dropout=float(ad["dropout"]), use_layernorm=ad["use_layernorm"]).to(dev)
    icl = m._build_icl_predictor_from_hparams(hp).to(dev)
    net = m._TSEncoderAdapterPlusOrionICL(tsencoder_model=enc, adapter=adp, icl_predictor=icl, tsencoder_seq_len=512)
    sd = m._extract_full_state_dict(torch.load(TIC_CK / "TSEncoder_orion_icl_fullv1.0.pt", map_location="cpu", weights_only=True))
    net.load_state_dict(sd, strict=True)
    return m, net.eval().requires_grad_(False)


def main() -> int:
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score, recall_score,
                                 roc_auc_score)

    from eval_raindrop import drop_obs, drop_sensors, npz_path
    from fm_embed import ffill, resize
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM", "MIMIC3", "EICU", "KGS", "TS2C"], required=True)
    p.add_argument("--fm", choices=["ticfm", "unishape"], required=True)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--tag", default="a100")
    p.add_argument("--device", default="cuda")
    p.add_argument("--bs", type=int, default=1024, help="series per forward")
    p.add_argument("--limit", type=int, default=0, help="smoke test: N train / test records, nothing written")
    p.add_argument("--clfs", default="tabpfn,lr,rf", help="unishape classifiers")
    a = p.parse_args()
    dev = a.device
    d = np.load(npz_path(a.dataset))
    y, S, Xall = d["y"].astype(int), d["static"].astype(np.float32), d["X"].astype(np.float32)
    tr, te = d[f"s{a.split}_train"], d[f"s{a.split}_test"]
    if a.limit:
        rng = np.random.default_rng(0)
        pick = lambda v: np.concatenate([rng.permutation(v[y[v] == k])[:max(2, a.limit // len(np.unique(y)))] for k in np.unique(y)])  # noqa: E731
        tr, te = pick(tr), pick(te)
    n_cls = int(y.max()) + 1
    out = ROOT / "results" / f"raindrop_{a.dataset.lower()}.csv"
    with open(out, newline="") as f:
        rows = list(csv.reader(f))
    fields, done = rows[0], {(r[1], r[2]) for r in rows[1:] if len(r) > 2}
    sync = (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None)
    if dev == "cuda":
        torch.cuda.init()

    t0 = time.perf_counter()
    if a.fm == "ticfm":
        m, net = load_ticfm(dev)
        enc, dim = net.tsencoder_model, 512
    else:
        from unishape_load import build
        enc, dim = build("zeroshot", 4).to(dev).eval(), 128
    sync()
    t_load = time.perf_counter() - t0

    @torch.no_grad()
    def emb(X):  # (n, C, L) -> (n, C, dim) float32, zero-series embedding where a sensor has no reading
        n, C, L = X.shape
        r = resize(X).reshape(n * C, -1)
        h = np.isfinite(r).any(1)
        E = np.empty((n * C, dim), np.float32)
        E[~h] = enc(torch.zeros(1, 1, 512, device=dev)).float().cpu().numpy()
        idx = np.flatnonzero(h)
        for i in range(0, len(idx), a.bs):
            j = idx[i:i + a.bs]
            E[j] = enc(torch.from_numpy(ffill(r[j])).float()[:, None].to(dev)).float().cpu().numpy()
        return E.reshape(n, C, dim)

    def metrics(pr, yt):
        pred = pr.argmax(1)
        row = dict(accuracy=accuracy_score(yt, pred), precision=precision_score(yt, pred, average="macro", zero_division=0),
                   recall=recall_score(yt, pred, average="macro"), f1=f1_score(yt, pred, average="macro"))
        if n_cls == 2:
            row.update(auroc=roc_auc_score(yt, pr[:, 1]), auprc=average_precision_score(yt, pr[:, 1]))
        return row

    def write(method, pr, n_feat, total, notes):
        row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), method=method, split=a.split,
                   n_train=len(tr), n_test=len(te), n_features=n_feat, total_time=round(total, 1),
                   gpu=torch.cuda.get_device_name(0) if dev == "cuda" else dev, host=socket.gethostname(),
                   notes=notes, **metrics(pr, y[te]))
        print(f"[ok] {a.dataset} {method} split {a.split} " + " ".join(f"{k} {row[k]:.4f}" for k in
              ("auroc", "auprc", "accuracy", "f1") if k in row) + f" time {total:.1f}s", flush=True)
        if not a.limit and (method, str(a.split)) not in done:
            with open(out, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields, extrasaction="ignore").writerow(row)

    t0 = time.perf_counter()
    Etr = emb(Xall[tr])
    sync()
    t_tr = time.perf_counter() - t0
    tests, miss = {}, {}
    for r in (0, 10, 20, 30, 40, 50):
        t0 = time.perf_counter()
        if a.dataset == "KGS":
            Xte, gone = drop_obs(Xall[te], r / 100, a.split), []
            miss[r] = f" | drop_obs={r / 100} test only, test missing {np.isnan(Xall[te]).mean():.3f} -> {np.isnan(Xte).mean():.3f}" if r else ""
            E = emb(Xte)
        elif a.dataset == "TS2C" and r:
            gone = drop_sensors(Xall[te[:1]], a.dataset, 0.51 if r == 50 else r / 100, "random", a.split)[1]
            E = tests[0][0].copy()
            E[:, gone] = emb(np.full((1, 1, Xall.shape[-1]), np.nan, np.float32))[0, 0]
        else:
            Xte, gone = drop_sensors(Xall[te], a.dataset, r / 100, "random", a.split)
            E = emb(Xte)
        sync()
        tests[r] = (E, gone, time.perf_counter() - t0)
    print(f"{a.dataset} {a.fm} split {a.split}: load {t_load:.1f}s  encode train {t_tr:.1f}s  test {tests[0][2]:.1f}s", flush=True)
    sfx = lambda r: "drop0" if r == 0 else f"{'odrop' if a.dataset == 'KGS' else 'rdrop'}{r}"  # noqa: E731
    q = lambda r: 0.51 if a.dataset == "TS2C" and r == 50 else r / 100  # noqa: E731
    drop_note = lambda r, g: (f" | drop_ratio={q(r)} random fixed sensors {g}" if g else "") + miss.get(r, "")  # noqa: E731

    if a.fm == "ticfm":
        @torch.no_grad()
        def reps(E):  # sum over sensors, then adapter -> (n, 512)
            o = []
            for i in range(0, len(E), 4096):
                o.append(net.adapter(torch.from_numpy(E[i:i + 4096]).to(dev).sum(1)[None])[0])
            return torch.cat(o)

        @torch.no_grad()
        def icl(Rtr, ytr, Rte, q=1024):  # queries cannot see each other (split mask), so chunking is exact
            o = []
            for i in range(0, len(Rte), q):
                lg = net.icl_predictor(torch.cat([Rtr, Rte[i:i + q]])[None].clone(), y_train=ytr[None].float(), return_logits=True,
                                       softmax_temperature=0.9)
                o.append(lg[0, :, :n_cls].float().softmax(-1).cpu().numpy())
            return np.concatenate(o)

        t0 = time.perf_counter()
        Rtr = reps(Etr)
        t_rep = time.perf_counter() - t0
        ytr_all = torch.from_numpy(y[tr]).to(dev)
        for name, size in (("ticfm_all", len(tr)), ("ticfm_128", 128)):
            size = min(size, len(tr))
            for r in (0, 10, 20, 30, 40, 50):
                E, gone, t_te = tests[r]
                while True:
                    try:
                        sup = np.arange(len(tr)) if size >= len(tr) else m._select_support_indices(y[tr], size, a.split)
                        t1 = time.perf_counter()
                        pr = icl(Rtr[sup], ytr_all[sup], reps(E))
                        sync()
                        t_icl = time.perf_counter() - t1
                        break
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        size //= 2
                        print(f"  out of memory, context -> {size}", flush=True)
                write(f"{name}_{a.tag}_{sfx(r)}", pr, 512, t_load + t_tr + t_rep + t_te + t_icl,
                      f"TIC-FM direct in-context, sum_embed, context {len(sup)} of {len(tr)} train records, no static; load "
                      f"{t_load:.1f}s encode train {t_tr:.1f}s test {t_te:.1f}s in-context {t_icl:.1f}s" + drop_note(r, gone))
        return 0

    import eval_pyr
    from eval_fm import table
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    n_te = len(te)
    ids_tr, ids_te = np.arange(len(tr)), len(tr) + np.arange(6 * n_te)
    Sx = np.concatenate([S[tr]] + [S[te]] * 6)
    t0 = time.perf_counter()
    Ztr, Zte, ev = table(np.concatenate([Etr] + [tests[r][0] for r in (0, 10, 20, 30, 40, 50)]), Sx, ids_tr, ids_te, 500)
    t_tab = time.perf_counter() - t0  # PCA fit on train + transform of train and the 6 test sets
    for clf_name in a.clfs.split(","):
        t0 = time.perf_counter()
        if clf_name == "tabpfn":
            clf = eval_pyr.tabpfn(0, all_features=True).fit(Ztr, y[tr])
        elif clf_name == "lr":
            clf = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Ztr, y[tr])
        else:
            clf = make_pipeline(SimpleImputer(), RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0)).fit(Ztr, y[tr])
        t_fit = time.perf_counter() - t0
        for k, r in enumerate((0, 10, 20, 30, 40, 50)):
            E, gone, t_te = tests[r]
            t0 = time.perf_counter()
            Z = Zte[k * n_te:(k + 1) * n_te]
            pr = eval_pyr.predict_proba(clf, Z) if clf_name == "tabpfn" else clf.predict_proba(Z)
            t_p = time.perf_counter() - t0
            write(f"unishape_{clf_name}_{a.tag}_{sfx(r)}", pr, Ztr.shape[1], t_load + t_tr + t_te + t_tab + t_fit + t_p,
                  f"UniShape zeroshot embeddings {E.shape[1]}x{dim} -> standardize + PCA 500 ({ev:.1%} var) + static {S.shape[1]}; "
                  f"load {t_load:.1f}s encode train {t_tr:.1f}s test {t_te:.1f}s table {t_tab:.1f}s (6 test sets) fit {t_fit:.1f}s "
                  f"predict {t_p:.1f}s" + drop_note(r, gone))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
