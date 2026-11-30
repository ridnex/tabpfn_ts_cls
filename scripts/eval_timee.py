"""TimEE (automl/timee, liamsbhoo/timee; end-to-end in-context TSC) on the Raindrop splits, P12 / P19 / PAM.

    PYTHONPATH=third_party_timee:src:scripts python scripts/eval_timee.py --dataset P12 --mode raw --splits 1
TimEE as released: TimeeClassifier (univariate checkpoint; multivariate = each channel classified alone and the
class probabilities averaged; 4-member ensemble interpolate {256, 512} x {raw, first difference}; > 10 classes
one-vs-rest). Static features are NOT used (TimEE takes series only). Two ways to give the missing values:
  raw   NaN kept: TimEE's own handling (nan-mean stats, NaN -> 0 after its normalisation; its linear resampling
        spreads a NaN to the neighbouring resampled points)
  fill  forward fill per (record, sensor), leading gap back-filled; never-observed sensor -> 0 (as fm_embed.py)
Memory: TimEE builds dense N x N boolean masks (N = train + test series) for its cross-series attention, so the
full Raindrop training sets do not fit on any GPU. `--exact-attn` (default on) replaces that masked attention by
the SAME computation without the mask (support -> support; query -> support + itself), checked equal to the
original on small data (scripts/eval_timee.py --check). Everything else is TimEE's code.
total_time = weights load + predict (one split per process, CUDA start-up not counted). -> results/raindrop_{ds}.csv,
method timee_{mode}{tag}
"""
from __future__ import annotations

import argparse
import csv
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


class SupportMask:
    """Stands for TimEE's mask 'every series attends to the n_train support series, plus itself'."""

    def __init__(self, n_train: int):
        self.n = n_train


def _support_attention(Q, K, V, n, budget=1.5e9):
    """Exact softmax attention (scale 1, as TimEE) where rows < n see keys < n, rows >= n see keys < n + self."""
    out = torch.empty_like(Q)
    out[:, :, :n] = F.scaled_dot_product_attention(Q[:, :, :n], K[:, :, :n], V[:, :, :n], scale=1.0)
    b, h, N, _ = Q.shape
    Ks, Vs = K[:, :, :n], V[:, :, :n]
    step = max(1, int(budget // (b * h * n * 4 * 3)))
    for a in range(n, N, step):
        q, k, v = Q[:, :, a:a + step], K[:, :, a:a + step], V[:, :, a:a + step]
        s = q @ Ks.transpose(-1, -2)                                  # (b, h, nq, n)
        s_self = (q * k).sum(-1, keepdim=True)                         # (b, h, nq, 1)
        m = torch.maximum(s.amax(-1, keepdim=True), s_self)
        w, w_self = torch.exp(s - m), torch.exp(s_self - m)
        out[:, :, a:a + step] = (w @ Vs + w_self * v) / (w.sum(-1, keepdim=True) + w_self)
    return out


def patch_timee():
    from einops import rearrange
    from timee.model import layers, model as tm
    orig_mha = layers.MHA.forward

    def mha_forward(self, x, attention_mask, position_ids=None):
        if not isinstance(attention_mask, SupportMask) and attention_mask is not None:
            return orig_mha(self, x, attention_mask, position_ids)
        Q, K, V = (self._split_heads(f(x)) for f in (self.q, self.k, self.v))
        if self.use_rope:
            layers.validate_rope(position_ids)
            cos, sin = self.rope(x, position_ids)
            n_prefix = Q.shape[2] - position_ids.shape[1]
            Qp, Kp = layers.RoPE.apply_rotary_pos_emb(Q[:, :, n_prefix:], K[:, :, n_prefix:], cos, sin, unsqueeze_dim=1)
            Q, K = torch.cat([Q[:, :, :n_prefix], Qp], 2), torch.cat([K[:, :, :n_prefix], Kp], 2)
        if attention_mask is None:  # TimEE's all-True horizontal mask
            o = F.scaled_dot_product_attention(Q, K, V, scale=1.0)
        else:
            o = _support_attention(Q, K, V, attention_mask.n)
        return self.o(self._combine_heads(o))

    def forward(self, x, y, eval_pos):  # = TimeeModel.forward, masks replaced (same math)
        x_BNS, y_BN, n_train = x, y, eval_pos
        batch_size, num_series, _ = x_BNS.shape
        patch_stats_BNPC, series_stats_BN12 = self._compute_stats_embeddings(x_BNS)
        x_BNS, _ = self.instance_norm_sequence(x_BNS)
        x_BSN = rearrange(x_BNS, "b n s -> b s n")
        x_BSN, _ = self.instance_norm_series(x_BSN, eval_pos=n_train)
        x_BNS = rearrange(x_BSN, "b s n -> b n s")
        x_BNPQ = torch.nan_to_num(self.patch(x_BNS), nan=0.0)
        x_BNPD = self.patch_encoder(x_BNPQ)
        x_BNPD = x_BNPD + self.patch_stats_projection(patch_stats_BNPC)
        x_BNPD = x_BNPD + self.series_stats_projection(series_stats_BN12.expand(-1, -1, x_BNPD.shape[2], -1))
        class_embed_BN1D = self.class_embedding_for_patches(y_BN[:, :n_train], n_train).unsqueeze(2)
        x_BNPD = torch.cat([x_BNPD[:, :n_train] + class_embed_BN1D, x_BNPD[:, n_train:]], dim=1)
        x_BNPD = torch.cat([self.cls_tokens(batch_size, num_series), x_BNPD], dim=2)
        P1 = x_BNPD.shape[2]
        num_patches = P1 - self.num_cls_tokens
        sup = SupportMask(n_train)
        position_ids = torch.arange(num_patches, device=x_BNPD.device).unsqueeze(0).repeat(batch_size * num_series, 1)
        for layer in self.encoder_horizontal:
            x_BNPD = rearrange(x_BNPD, "b n p d -> (b n) p d")
            x_BNPD = layer(x=x_BNPD, attention_mask=None, position_ids=position_ids)
            x_BNPD = rearrange(x_BNPD, "(b n) p d -> b n p d", b=batch_size, n=num_series)
        for layer in self.encoder_vertical:
            x_BNPD = rearrange(x_BNPD, "b n p d -> (b p) n d")
            x_BNPD = layer(x=x_BNPD, attention_mask=sup, position_ids=None)
            x_BNPD = rearrange(x_BNPD, "(b p) n d -> b n p d", b=batch_size, p=P1)
        compression_mask = torch.ones((1, P1, P1), device=x_BNPD.device, dtype=torch.bool)
        compression_mask[:, :, :self.num_cls_tokens] = False
        x_BNPD = rearrange(x_BNPD, "b n p d -> (b n) p d")
        x_BNPD = self.last_horizontal_encoder(x=x_BNPD, attention_mask=compression_mask.expand(len(x_BNPD), -1, -1),
                                              position_ids=position_ids)
        x_BNPD = rearrange(x_BNPD, "(b n) p d -> b n p d", b=batch_size, n=num_series)
        row = self.cls_tokens_ln(x_BNPD[:, :, :self.num_cls_tokens]).flatten(-2, -1)
        class_embed_icl = self.class_embedding_icl(y_BN[:, :n_train], n_train)
        row = torch.cat([row[:, :n_train] + class_embed_icl, row[:, n_train:]], dim=1)
        for layer in self.icl_block:
            row = layer(x=row, attention_mask=sup, position_ids=None)
        return self.decoder_mlp(self.decoder_mlp_ln(row[:, n_train:]))

    layers.MHA.forward = mha_forward
    tm.TimeeModel.forward = forward


def fill(A: np.ndarray) -> np.ndarray:
    from fm_embed import ffill
    v = A.reshape(-1, A.shape[-1])
    ok = np.isfinite(v).any(1)
    out = np.zeros_like(v)
    out[ok] = ffill(v[ok])
    return out.reshape(A.shape)


def check() -> int:
    """Patched (mask-free) forward == original TimEE forward, small PAM / P12 data, CPU."""
    from timee import TimeeClassifier
    from timee.model import layers, model as tm
    from eval_raindrop import npz_path
    clf = TimeeClassifier.from_pretrained(device="cpu", use_ensemble=False)
    orig = layers.MHA.forward, tm.TimeeModel.forward
    for ds in ("PAM", "P12"):
        d = np.load(npz_path(ds))
        X, y = d["X"].astype(np.float32), d["y"]
        tr, te = d["s1_train"][:150], d["s1_test"][:40]
        for mode in ("raw", "fill"):
            A = X if mode == "raw" else fill(X)
            layers.MHA.forward, tm.TimeeModel.forward = orig
            p0 = clf.predict(A[tr][:, :2], y[tr], A[te][:, :2])[1]
            patch_timee()
            p1 = clf.predict(A[tr][:, :2], y[tr], A[te][:, :2])[1]
            print(f"{ds} {mode}: max |diff| {np.abs(p0 - p1).max():.2e}  (p range {p0.min():.3f}-{p0.max():.3f})", flush=True)
            assert np.abs(p0 - p1).max() < 1e-4
            layers.MHA.forward, tm.TimeeModel.forward = orig
    print("check ok")
    return 0


def main() -> int:
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    from eval_raindrop import npz_path
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["P12", "P19", "PAM"])
    p.add_argument("--mode", choices=["raw", "fill"], default="raw")
    p.add_argument("--splits", default="1,2,3,4,5")
    p.add_argument("--tag", default="")
    p.add_argument("--limit", type=int, default=0, help="smoke test: first N train / N//4 test rows, not saved")
    p.add_argument("--check", action="store_true")
    p.add_argument("--channels", type=int, default=0, help="smoke test: first K sensors only (needs --limit)")
    a = p.parse_args()
    if a.check:
        return check()
    from timee import TimeeClassifier
    patch_timee()
    torch.cuda.init()
    d = np.load(npz_path(a.dataset))
    X, y = d["X"].astype(np.float32), d["y"]
    if a.channels:
        assert a.limit, "--channels is for timing tests only"
        X = X[:, :a.channels]
    if a.mode == "fill":
        X = fill(X)
    out = ROOT / "results" / f"raindrop_{a.dataset.lower()}.csv"
    for split in map(int, a.splits.split(",")):
        tr, te = d[f"s{split}_train"], d[f"s{split}_test"]
        if a.limit:
            tr, te = tr[:a.limit], te[:a.limit // 4]
        t0 = time.perf_counter()
        clf = TimeeClassifier.from_pretrained(device="cuda")
        _, proba = clf.predict(X[tr], y[tr], X[te])
        torch.cuda.synchronize()
        tt = time.perf_counter() - t0
        yt, pred = y[te], proba.argmax(1)
        row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   method=f"timee_{a.mode}{a.tag}", split=split, n_train=len(tr), n_test=len(te),
                   n_features=X.shape[1], total_time=round(tt, 1), gpu=torch.cuda.get_device_name(0),
                   host=socket.gethostname(),
                   notes=f"TimEE 0.1.1 zero-shot, channel-independent, 4-member ensemble, no static; "
                         f"missing: {'NaN kept (TimEE own handling)' if a.mode == 'raw' else 'forward fill'}; "
                         f"exact mask-free attention; peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        if proba.shape[1] == 2:
            row.update(auroc=roc_auc_score(yt, proba[:, 1]), auprc=average_precision_score(yt, proba[:, 1]))
        row.update(accuracy=accuracy_score(yt, pred),
                   precision=precision_score(yt, pred, average="macro", zero_division=0),
                   recall=recall_score(yt, pred, average="macro"), f1=f1_score(yt, pred, average="macro"))
        print(f"[ok] {a.dataset} {row['method']} split {split} " +
              " ".join(f"{k} {row[k]:.4f}" for k in ("auroc", "auprc", "accuracy", "f1") if k in row) +
              f" time {tt:.1f}s peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        if a.limit:
            continue
        fields = next(csv.reader(open(out, newline="")))  # the file's own columns
        with open(out, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields, extrasaction="ignore").writerow(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
