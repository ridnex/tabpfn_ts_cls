"""Real DAG test: time series -> table with the TabPFN v1 prior's own DAG -> TabPFN-3 vs XGBoost.

    python scripts/eval_realdag.py --mode main --dataset P12 --split 1     # Part A + B, one CSV per task
    python scripts/eval_realdag.py --mode label                            # Part C (label from a DAG node)
    python scripts/eval_realdag.py --mode checks                           # checks 1-4 (exit code 1 = failed)
    python scripts/eval_realdag.py --mode official --npz f.npz             # internal: runs the REAL mlp.py
                                                                             (own process, v1 `tabpfn` package)
Part A tables (roots = every value (sensor, time) + one "measured" flag per value; missing = 0):
  R0 raw points as columns, NaN kept, no DAG (1 table)     D1 official DAG on these roots
  D2 = D1 (same graph, same weights) but every layer-1 node keeps a random subset of the values it sees in D1
Part B tables (256 base questions, same per seed):
  B1 interval    B2 interval + mixing    B3 scattered slots    B4 scattered + mixing
Generator = line-by-line copy of third_party_v1/tabpfn/priors/mlp.py (class MLP, is_causal) and of the samplers in
priors/differentiable_prior.py, setting ranges = model_configs.get_diff_causal. Check 1 compares it with the
official code in a separate process (this process only ever imports TabPFN-3 as `tabpfn`).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import random
import socket
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "results"
K = 256           # columns of every DAG / 2x2 table
REF_ROOTS = 12    # the original prior has about 12 roots
TABLES = ["R0", "D1", "D2", "B1", "B2", "B3", "B4"]
FIELDS = ["timestamp", "part", "dataset", "split", "table", "model", "members", "seeds", "auroc", "auprc",
          "accuracy", "f1", "n_train", "n_test", "n_features", "feat_time", "model_time", "peak_gpu_gb",
          "gpu", "host", "job", "settings", "notes"]
DAG_FIELDS = ["dataset", "split", "kind", "member", "seed", "n_roots", "activation", "num_layers", "hidden",
              "init_std", "noise_std", "dropout", "block_wise", "in_clique", "n_nodes", "n_cols", "n_const",
              "roots_min", "roots_median", "roots_max", "l1_values_median", "l1_in_std", "sat_tanh", "relu_zero",
              "test_nonfinite", "redraws"]
LABEL_FIELDS = ["timestamp", "setting", "dag", "seed", "redraws", "model", "auroc", "n_features", "pos_train",
                "pos_test", "activation", "num_layers", "init_std", "noise_std", "model_time", "gpu", "job"]


def seed_all(s: int) -> None:
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def append(path: Path, fields, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


# ------------------------------------------------------------------ official setting ranges + samplers
def causal_ranges():
    """= third_party_v1/tabpfn/model_configs.py get_diff_causal (check 1 compares the two dicts)."""
    from torch import nn
    tf = dict(distribution="meta_choice", choice_values=[True, False])
    return {
        "num_layers": dict(distribution="meta_gamma", max_alpha=2, max_scale=3, round=True, lower_bound=2),
        "prior_mlp_hidden_dim": dict(distribution="meta_gamma", max_alpha=3, max_scale=100, round=True, lower_bound=4),
        "prior_mlp_dropout_prob": dict(distribution="meta_beta", scale=0.6, min=0.1, max=5.0),
        "noise_std": dict(distribution="meta_trunc_norm_log_scaled", max_mean=.3, min_mean=0.0001, round=False,
                          lower_bound=0.0),
        "init_std": dict(distribution="meta_trunc_norm_log_scaled", max_mean=10.0, min_mean=0.01, round=False,
                         lower_bound=0.0),
        "num_causes": dict(distribution="meta_gamma", max_alpha=3, max_scale=7, round=True, lower_bound=2),
        "is_causal": dict(tf), "pre_sample_weights": dict(tf), "y_is_effect": dict(tf),
        "sampling": dict(distribution="meta_choice", choice_values=["normal", "mixed"]),
        "prior_mlp_activations": dict(distribution="meta_choice_mixed", choice_values=[nn.Tanh, nn.Identity, nn.ReLU]),
        "block_wise_dropout": dict(tf), "sort_features": dict(tf), "in_clique": dict(tf)}


# Not in get_diff_causal. mix_activations / pre_sample_causes: model_configs.get_general_config.
# scale_weights_sqrt / random_feature_rotation: only set in the config stored in the v1 checkpoint and its notebook.
FIXED = dict(mix_activations=False, pre_sample_causes=True, prior_mlp_scale_weights_sqrt=True,
             random_feature_rotation=True)


def _draw(v):
    """One DifferentiableHyperparameter.forward(): draws the meta parameters, returns a value or a callable."""
    import torch
    from scipy import stats
    u = lambda a, b: np.random.uniform(a, b)  # noqa: E731
    d = v["distribution"]
    if d == "meta_beta":
        b, k = u(v["min"], v["max"]), u(v["min"], v["max"])
        return lambda: v["scale"] * np.random.beta(b, k)
    if d == "meta_gamma":
        al, sc = u(0.0, math.log(v["max_alpha"])), u(0.0, v["max_scale"])
        return lambda: v["lower_bound"] + round(np.random.gamma(math.exp(al), sc / math.exp(al)))
    if d == "meta_trunc_norm_log_scaled":
        lm = u(math.log(v["min_mean"]), math.log(v["max_mean"]))
        ls = u(math.log(0.01), math.log(1.0))
        mu, sg = math.exp(lm), math.exp(lm) * math.exp(ls)
        return lambda: v["lower_bound"] + stats.truncnorm((0 - mu) / sg, (1000000 - mu) / sg, loc=mu, scale=sg).rvs(1)[0]
    lo, hi = (-3.0, 5.0) if d == "meta_choice" else (-5.0, 6.0)
    w = torch.softmax(torch.tensor([1.0] + [u(lo, hi) for _ in v["choice_values"][1:]], dtype=torch.float), 0)
    pick = lambda: v["choice_values"][torch.multinomial(w, 1, replacement=True).numpy()[0]]  # noqa: E731
    if d == "meta_choice":
        return pick()
    return lambda: (lambda: pick()())


def sample_hp() -> dict:
    """Same draws, same order as DifferentiableHyperparameterList + the callable step of FlexibleCategorical."""
    passed = {k: _draw(v) for k, v in causal_ranges().items()}
    hp = {k: (v() if callable(v) else v) for k, v in passed.items()}
    return {**hp, **FIXED, "is_causal": True}


# ------------------------------------------------------------------ the generator (copy of mlp.py, class MLP)
class DAG:
    """Weights of one DAG. n_roots=None: the official random causes. n_roots=int: real roots are passed in."""

    def __init__(self, hp, num_features, dev, n_roots=None, rescale=False):
        import torch
        from torch import nn
        self.hp, self.nf, self.dev, self.real = hp, num_features, dev, n_roots is not None
        shared = None if hp["mix_activations"] else hp["prior_mlp_activations"]()
        new_act = hp["prior_mlp_activations"] if hp["mix_activations"] else (lambda: shared)
        with torch.no_grad():
            assert hp["num_layers"] >= 2
            H = self.hidden = max(hp["prior_mlp_hidden_dim"], 1 + 2 * num_features)
            self.n_roots = n_roots if self.real else hp["num_causes"]
            if hp["pre_sample_causes"] and not self.real:
                m = np.random.normal(0, 1, (self.n_roots))
                s = np.abs(np.random.normal(0, 1, (self.n_roots)) * m)
                self.c_mean, self.c_std = torch.tensor(m, device=dev), torch.tensor(s, device=dev)
            self.lin = [nn.Linear(self.n_roots, H, device=dev)]
            self.noise, self.act = [], []
            for _ in range(hp["num_layers"] - 1):
                self.noise.append(torch.abs(torch.normal(torch.zeros(size=(1, H), device=dev), float(hp["noise_std"])))
                                  if hp["pre_sample_weights"] else float(hp["noise_std"]))
                self.act.append(new_act())
                self.lin.append(nn.Linear(H, H))
            root = 1 / 2 if hp["prior_mlp_scale_weights_sqrt"] else 1
            i = 0
            for layer in self.lin:
                p = layer.weight
                if hp["block_wise_dropout"]:
                    nn.init.zeros_(p)
                    nb = random.randint(1, math.ceil(math.sqrt(min(p.shape[0], p.shape[1]))))
                    w, h = p.shape[0] // nb, p.shape[1] // nb
                    keep = (nb * w * h) / p.numel()
                    for b in range(nb):
                        nn.init.normal_(p[w * b: w * (b + 1), h * b: h * (b + 1)], std=hp["init_std"] / keep ** root)
                else:
                    dp = min(hp["prior_mlp_dropout_prob"] if i > 0 else 0.0, 0.99)
                    nn.init.normal_(p, std=hp["init_std"] / (1. - dp ** root))
                    p *= torch.bernoulli(torch.zeros_like(p) + 1. - dp)
                i += 2  # weight, bias (the bias keeps nn.Linear's default init, as in the official code)
            self.W = [layer.weight.detach().to(dev) for layer in self.lin]
            self.b = [layer.bias.detach().to(dev) for layer in self.lin]
            if rescale:
                self.W[0] = self.W[0] / math.sqrt(self.n_roots / REF_ROOTS)

    def sparsify(self, C, T, seed):
        """D2: every layer-1 node keeps k of the m values it sees in D1 (value + flag together), k log-uniform in
        [3, m], weights x sqrt(m / k). Own random stream -> everything else stays as in D1."""
        import torch
        g = torch.Generator().manual_seed(50_000 + seed)
        W = self.W[0].view(self.hidden, C, 2, T)
        cand = (W != 0).any(2).reshape(self.hidden, C * T)                     # value or flag has a weight
        m = cand.sum(1)
        u = torch.rand(self.hidden, generator=g).to(self.dev)
        lo = torch.minimum(m, torch.tensor(3, device=self.dev)).clamp(min=1).float()
        k = torch.exp(lo.log() + u * (m.clamp(min=1).float().log() - lo.log())).round().long()
        k = torch.minimum(k, m)
        score = torch.rand((self.hidden, C * T), generator=g).to(self.dev)
        rank = torch.where(cand, score, 2.0).argsort(1).argsort(1)
        keep = (rank < k[:, None]) & cand
        sc = torch.sqrt(m.clamp(min=1).float() / k.clamp(min=1).float())
        self.W[0] = (W * keep.view(self.hidden, C, 1, T) * sc[:, None, None, None]).reshape(self.hidden, -1)

    def causes(self, n):
        """Official random roots, (n, 1, num_causes)."""
        import torch
        hp, dev = self.hp, self.dev
        if hp["pre_sample_causes"]:
            mean = self.c_mean.unsqueeze(0).unsqueeze(0).tile((n, 1, 1))
            std = self.c_std.unsqueeze(0).unsqueeze(0).tile((n, 1, 1))
        if hp["sampling"] == "normal":
            if hp["pre_sample_causes"]:
                return torch.normal(mean, std.abs()).float()
            return torch.normal(0., 1., (n, 1, self.n_roots), device=dev).float()
        zipf_p, multi_p, normal_p = random.random() * 0.66, random.random() * 0.66, random.random() * 0.66  # noqa: F841

        def one(j):
            if random.random() > normal_p:
                if hp["pre_sample_causes"]:
                    return torch.normal(mean[:, :, j], std[:, :, j].abs()).float()
                return torch.normal(0., 1., (n, 1), device=dev).float()
            if random.random() > multi_p:
                x = torch.multinomial(torch.rand((random.randint(2, 10))), n, replacement=True).to(dev).unsqueeze(-1).float()
                return (x - torch.mean(x)) / torch.std(x)
            x = torch.minimum(torch.tensor(np.random.zipf(2.0 + random.random() * 2, size=(n)), device=dev)
                              .unsqueeze(-1).float(), torch.tensor(10.0, device=dev))
            return x - torch.mean(x)
        return torch.cat([one(j).unsqueeze(-1) for j in range(self.n_roots)], -1)

    def forward(self, n=None, roots=None, noise=True):
        """-> x (n, num_features), y (n,), feature node ids, y node id. Without noise nothing random depends on n."""
        import torch
        import torch.nn.functional as F
        hp = self.hp
        with torch.no_grad():
            v = self.causes(n) if roots is None else roots[:, None, :]
            v = F.linear(v, self.W[0], self.b[0])
            self.l1_in = v[:, 0]
            nodes = []
            for a, W, b, s in zip(self.act, self.W[1:], self.b[1:], self.noise):
                h = a(v)
                if not nodes:
                    self.l1_act = h[:, 0]
                v = F.linear(h, W, b)
                if noise:
                    v = v + torch.normal(torch.zeros_like(v), s)
                nodes.append(v)
            N = len(nodes) * self.hidden
            self.n_nodes = N
            if hp["in_clique"]:
                perm = random.randint(0, N - 1 - self.nf) + torch.randperm(1 + self.nf, device=self.dev)
            else:
                perm = torch.randperm(N - 1, device=self.dev)
            iy = N - 1 if hp["y_is_effect"] else int(perm[0])
            ix = perm[1:1 + self.nf]
            if hp["sort_features"]:
                ix, _ = torch.sort(ix)
            if hp["random_feature_rotation"]:
                ix = ix[(torch.arange(len(ix), device=self.dev) + random.randrange(len(ix))) % len(ix)]
            flat = torch.cat(nodes, -1)[:, 0]
            return flat[:, ix], flat[:, iy], ix, iy

    def stats(self, ix):
        """Check 4: roots with a path of non-zero weights to each column, saturation of the layer-1 values."""
        import torch
        reach = (self.W[0] != 0).float()
        l1 = reach.sum(1)
        out = []
        for W in self.W[1:]:
            reach = ((W != 0).float() @ reach > 0).float()
            out.append(reach.sum(1))
        seen = torch.cat(out)[ix].cpu().numpy()
        name = type(self.act[0]).__name__
        h, hp = self.l1_act, self.hp
        l1v = l1.median().item() / (2 if self.real else 1)
        return dict(n_roots=self.n_roots, activation=name, num_layers=hp["num_layers"], hidden=self.hidden,
                    init_std=float(hp["init_std"]), noise_std=float(hp["noise_std"]),
                    dropout=float(hp["prior_mlp_dropout_prob"]), block_wise=hp["block_wise_dropout"],
                    in_clique=hp["in_clique"], n_nodes=self.n_nodes, roots_min=seen.min(),
                    roots_median=np.median(seen), roots_max=seen.max(), l1_values_median=l1v,
                    l1_in_std=float(self.l1_in.std(0).median()),
                    sat_tanh=float((h.abs() > 0.99).float().mean()) if name == "Tanh" else "",
                    relu_zero=float((h == 0).float().mean()) if name == "ReLU" else "")


def constant(F):
    """Constant on these (train) rows, up to float32 rounding."""
    a, b = F.min(0), F.max(0)
    return (b.astype(np.float64) - a) <= 1e-6 * np.maximum(np.abs(a), np.abs(b)).astype(np.float64)


def finish(x, n_tr):
    """Raw DAG nodes -> table: drop train-constant columns, standardize with train rows (float64, since raw nodes can
    be ~1e20). Values outside float32 in TEST rows only -> NaN. Returns table, kept mask, number of such values."""
    keep = ~constant(x[:n_tr])
    x = x[:, keep].astype(np.float64)
    if x.shape[1] == 0:
        return x.astype(np.float32), keep, 0
    bad = ~np.isfinite(x)
    x[bad] = np.nan
    x = ((x - x[:n_tr].mean(0)) / x[:n_tr].std(0)).astype(np.float32)
    x[~np.isfinite(x)] = np.nan
    return x, keep, int(bad.sum())


# ------------------------------------------------------------------ data
def prepare(X, tr, te):
    """(train + test, C, T) z-scored per sensor with train statistics, NaN = missing; train rows first."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nan_to_num(np.nanmean(X[tr], axis=(0, 2), keepdims=True))
        sd = np.nan_to_num(np.nanstd(X[tr], axis=(0, 2), keepdims=True))
    return ((np.concatenate([X[tr], X[te]]) - mu) / np.where(sd > 0, sd, 1.0)).astype(np.float32)


def real_roots(Xn, dev):
    """(n, C, T) -> (n, C*2*T): sensor 1 values, sensor 1 flags, sensor 2 values, ... (missing value = 0)."""
    import torch
    obs = np.isfinite(Xn)
    Z = np.concatenate([np.where(obs, Xn, 0), obs], 2).astype(np.float32).reshape(len(Xn), -1)
    return torch.from_numpy(Z).to(dev)


class Tables:
    """All tables of one dataset split. The label is not an input."""

    def __init__(self, Xn, n_tr, static, dev, r0_pool=1):
        self.Xn, self.n_tr, self.static, self.dev, self.r0_pool = Xn, n_tr, static, dev, r0_pool
        self.n, self.C, self.T = Xn.shape
        self._roots = self._G = None
        self.seeds, self.log = {}, []

    def add_static(self, F):
        return F if self.static is None else np.hstack([F, self.static]).astype(np.float32)

    def r0(self):
        X = self.Xn
        for _ in range(int(math.log2(self.r0_pool))):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                X = np.nanmean(X.reshape(self.n, self.C, -1, 2), 3)
        F = X.reshape(self.n, -1)
        return self.add_static(F[:, np.isfinite(F[:self.n_tr]).any(0)])  # columns never seen in train carry nothing

    # Part A -------------------------------------------------------
    def one_dag(self, kind, seed):
        if self._roots is None:
            self._roots = real_roots(self.Xn, self.dev)
        seed_all(seed)
        d = DAG(sample_hp(), K, self.dev, n_roots=self._roots.shape[1], rescale=True)
        if kind == "D2":
            d.sparsify(self.C, self.T, seed)
        x, _, ix, _ = d.forward(roots=self._roots, noise=False)
        return d, x.cpu().numpy(), ix

    def dag(self, kind, m):
        """Member m: seed m; if D1 or D2 is not finite on train (or all constant): seed m+8, m+16, ... for both."""
        cache = {}
        if m not in self.seeds:
            seed, tries = m, 0
            while True:
                ok = True
                for kd in ("D1", "D2"):
                    cache[kd] = self.one_dag(kd, seed)
                    x = cache[kd][1][:self.n_tr]
                    ok &= bool(np.isfinite(x).all()) and not constant(x).all()
                if ok:
                    break
                print(f"  [redraw] member {m}: seed {seed} not usable -> {seed + 8}", flush=True)
                seed, tries = seed + 8, tries + 1
            self.seeds[m] = (seed, tries)
        seed, tries = self.seeds[m]
        d, x, ix = cache.get(kind) or self.one_dag(kind, seed)
        F, keep, bad = finish(x, self.n_tr)
        self.log.append(dict(d.stats(ix), kind=kind, member=m, seed=seed, n_cols=F.shape[1],
                             n_const=int((~keep).sum()), test_nonfinite=bad, redraws=tries))
        return self.add_static(F)

    # Part B -------------------------------------------------------
    def windows(self, kind, m):
        """Base questions of seed m: chan, stat and the slot mask (K, T). Scattered: same number of slots."""
        from tsfm.model.intervals import sample_questions
        c, s, e, st = sample_questions(self.C, self.T, K, np.random.default_rng(m))
        if kind in ("B1", "B2"):
            t = np.arange(self.T)[None]
            return c, st, (t >= s[:, None]) & (t < e[:, None]), (c, s, e, st)
        rank = np.random.default_rng(30_000 + m).random((K, self.T)).argsort(1).argsort(1)
        return c, st, rank < (e - s)[:, None], None

    def base(self, kind, m):
        import torch
        from tsfm.model.intervals import STATS
        from tsfm.model.intervals_gpu import IntervalGPU
        if self._G is None:
            self._G = IntervalGPU(self.Xn, device=self.dev)
        G = self._G
        c, st, W, q = self.windows(kind, m)
        if q is not None:
            return G.features(q)
        out = torch.empty(self.n, K, device=self.dev)  # same statistics code, slots given by W
        for s in np.unique(st):
            j = np.flatnonzero(st == s)
            Wj, cj = torch.as_tensor(W[j], device=self.dev), torch.as_tensor(c[j], device=self.dev)
            step = max(1, int(1e9 // (len(j) * self.T * 8 * 6)))
            for r in range(0, self.n, step):
                v = G.X[r:r + step].to(self.dev)[:, cj, :].to(G.dtype)
                out[r:r + step, torch.as_tensor(j, device=self.dev)] = \
                    G._stat(STATS[s], v, torch.isfinite(v) & Wj).float()
        return out.cpu().numpy()

    def mix(self, F, m):
        """2 layers x 256 nodes: act(sum of w * parent) over the present parents (2-3 parents, train-standardized,
        normal weights, Tanh / Identity / ReLU). Table = 256 random nodes of the 768. Same graph for B2 and B4."""
        rng = np.random.default_rng(40_000 + m)

        def z(A):
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                mu, sd = np.nan_to_num(np.nanmean(A[:self.n_tr], 0)), np.nan_to_num(np.nanstd(A[:self.n_tr], 0))
            return (A - mu) / np.where(sd > 1e-8, sd, 1.0)
        acts = [np.tanh, lambda v: v, lambda v: np.maximum(v, 0)]
        nodes, Z = [F.astype(np.float64)], [z(F.astype(np.float64))]
        for _ in range(2):
            Zp = np.concatenate(Z, 1)
            new = np.empty((len(F), K))
            for j in range(K):
                k = int(rng.integers(2, 4))
                P = Zp[:, rng.choice(Zp.shape[1], k, replace=False)]
                v = acts[rng.integers(3)](np.nansum(P * rng.normal(size=k), 1))
                new[:, j] = np.where(np.isfinite(P).any(1), v, np.nan)
            nodes.append(new)
            Z.append(z(new))
        return np.concatenate(nodes, 1)[:, rng.choice(3 * K, K, replace=False)].astype(np.float32)

    def make(self, table, m):
        if table == "R0":
            return self.r0()
        if table in ("D1", "D2"):
            return self.dag(table, m)
        F = self.base(table, m)
        return self.add_static(self.mix(F, m) if table in ("B2", "B4") else F)


# ------------------------------------------------------------------ models
def fit_predict(model, Ftr, ytr, Fte, seed):
    if model == "tabpfn3":
        import eval_pyr
        seed_all(seed)
        clf = eval_pyr.tabpfn(seed, all_features=True, n_estimators=1).fit(Ftr, ytr)
        seed_all(seed)  # predict_proba reads the global random state: make it repeatable
        return eval_pyr.predict_proba(clf, Fte)
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, tree_method="hist", n_jobs=6,
                             random_state=seed).fit(Ftr, ytr).predict_proba(Fte)


def gpu_name():
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def job_id():
    a = os.environ.get("SLURM_ARRAY_JOB_ID")
    return f"{a}_{os.environ.get('SLURM_ARRAY_TASK_ID')}" if a else os.environ.get("SLURM_JOB_ID", "")


def main_task(a) -> int:
    import torch
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

    from eval_dag import load
    ds, split = a.dataset, a.split
    X, y, S, tr, te = load(ds, split)
    if a.max_train:
        tr = np.random.default_rng(0).choice(tr, a.max_train, replace=False)
        te = te[:a.max_train // 2]
    Xn = prepare(X, tr, te)
    n_tr, ytr, yte = len(tr), y[tr], y[te]
    n_cls = int(y.max()) + 1
    assert set(ytr) == set(range(n_cls)), "a class is missing in train"
    static = None if S.shape[1] == 0 else np.concatenate([S[tr], S[te]])
    del X
    T = Tables(Xn, n_tr, static, "cuda", a.r0_pool)
    out = Path(a.out_dir) / f"{ds}_s{split}.csv"
    done = set()
    if out.exists():
        done = {(r["table"], r["model"], int(r["members"])) for r in csv.DictReader(open(out))}
    for table in a.tables.split(","):
        M = 1 if table == "R0" else a.members
        todo = [m for m in a.models.split(",") if not all((table, m, k) in done for k in {1, M})]
        if not todo:
            print(f"[skip] {ds} s{split} {table}", flush=True)
            continue
        proba, t_model, peak = {m: 0.0 for m in todo}, {m: 0.0 for m in todo}, 0.0
        t_feat, cols, n_log = 0.0, [], len(T.log)
        for i in range(M):
            t0 = time.perf_counter()
            F = T.make(table, i)
            torch.cuda.empty_cache()
            t_feat += time.perf_counter() - t0
            cols.append(F.shape[1])
            for m in todo:
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                proba[m] = proba[m] + fit_predict(m, F[:n_tr], ytr, F[n_tr:], i)
                t_model[m] += time.perf_counter() - t0
                if m == "tabpfn3":
                    peak = max(peak, torch.cuda.max_memory_reserved() / 2 ** 30)
                torch.cuda.empty_cache()
                if i + 1 not in {1, M} or (table, m, i + 1) in done:
                    continue
                P = proba[m] / (i + 1)
                assert np.isfinite(P).all()
                pred = P.argmax(1)
                sd = [T.seeds[j][0] for j in range(i + 1)] if table in ("D1", "D2") else list(range(i + 1))
                row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           part="B" if table[0] == "B" else "A", dataset=ds, split=split, table=table, model=m,
                           members=i + 1, seeds=" ".join(map(str, sd)), accuracy=accuracy_score(yte, pred),
                           f1=f1_score(yte, pred, average="macro"), n_train=n_tr, n_test=len(te),
                           n_features=round(float(np.mean(cols)), 1), feat_time=round(t_feat, 1),
                           model_time=round(t_model[m], 1), peak_gpu_gb=round(peak, 1) if m == "tabpfn3" else "",
                           gpu=gpu_name(), host=socket.gethostname(), job=job_id(),
                           settings=("TabPFN-3 1 estimator all features" if m == "tabpfn3" else
                                     "XGBoost 100 trees depth 5 lr 0.1 hist") + f"; grid {T.C}x{T.T}" +
                                    (f"; r0_pool {a.r0_pool}" if table == "R0" else f"; {K} columns + static"),
                           notes="SMOKE" if a.max_train else "")
                if n_cls == 2:
                    row.update(auroc=roc_auc_score(yte, P[:, 1]), auprc=average_precision_score(yte, P[:, 1]))
                append(out, FIELDS, row)
                print(f"[ok] {ds} s{split} {table} {m} m{i + 1} cols {F.shape[1]} " +
                      " ".join(f"{k} {row[k]:.4f}" for k in ("auroc", "auprc", "accuracy", "f1") if k in row) +
                      f" feat {t_feat:.1f}s model {t_model[m]:.1f}s peak {peak:.1f}GB", flush=True)
        if table in ("D1", "D2"):
            for r in T.log[n_log:]:
                append(Path(a.out_dir) / f"dag_{ds}_s{split}.csv", DAG_FIELDS, dict(r, dataset=ds, split=split))
    print(f"[done] {ds} s{split}", flush=True)
    return 0


# ------------------------------------------------------------------ Part C
def label_dag(setting, i, data, dev):
    """DAG i with its own label. -> F (2000, cols), y01, DAG log, seed, redraws. First 1000 rows = train."""
    seed, tries, n = i, 0, 2000
    roots = None
    if setting != "official":
        X, tr = data[setting]
        rows = np.random.default_rng(60_000 + i).choice(tr, n, replace=False)
        roots = real_roots(prepare(X, rows[:1000], rows[1000:]), dev)
    while True:
        seed_all(seed)
        d = DAG(sample_hp(), K, dev, n_roots=None if roots is None else roots.shape[1], rescale=roots is not None)
        x, y, ix, iy = d.forward(n=n, roots=roots, noise=True)
        x, y = x.cpu().numpy(), y.cpu().numpy().astype(np.float64)
        why = ""
        if int(iy) in set(ix.tolist()):
            why = "label node is also a column"
        elif not (np.isfinite(x[:1000]).all() and np.isfinite(y).all()) or constant(x[:1000]).all():
            why = "not finite or all constant"
        else:
            y01 = (y > np.median(y[:1000])).astype(int)
            if min(np.bincount(y01[:1000], minlength=2).min(), np.bincount(y01[1000:], minlength=2).min()) < 50:
                why = "label (almost) constant"
        if not why:
            break
        print(f"  [redraw] {setting} dag {i} seed {seed}: {why}", flush=True)
        seed, tries = seed + 1000, tries + 1
    F, keep, bad = finish(x, 1000)
    log = dict(d.stats(ix), kind=f"label_{setting}", member=i, seed=seed, n_cols=F.shape[1],
               n_const=int((~keep).sum()), test_nonfinite=bad, redraws=tries)
    return F, y01, log, seed, tries


def label_task(a) -> int:
    from sklearn.metrics import roc_auc_score

    from eval_dag import load
    data = {}
    for ds in ("P12", "PAM"):
        X, _, _, tr, _ = load(ds, 1)
        data[f"D1_{ds}"] = (X, tr)
    out = Path(a.out_dir) / "label.csv"
    done = {(r["setting"], int(r["dag"]), r["model"]) for r in csv.DictReader(open(out))} if out.exists() else set()
    for i in range(a.dags):
        for setting in ("official", "D1_P12", "D1_PAM"):
            todo = [m for m in ("tabpfn3", "xgboost") if (setting, i, m) not in done]
            if not todo:
                continue
            F, y, log, seed, tries = label_dag(setting, i, data, "cuda")
            for m in todo:
                t0 = time.perf_counter()
                p = fit_predict(m, F[:1000], y[:1000], F[1000:], i)[:, 1]
                row = dict(timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"), setting=setting, dag=i,
                           seed=seed, redraws=tries, model=m, auroc=roc_auc_score(y[1000:], p), n_features=F.shape[1],
                           pos_train=y[:1000].mean(), pos_test=y[1000:].mean(), activation=log["activation"],
                           num_layers=log["num_layers"], init_std=log["init_std"], noise_std=log["noise_std"],
                           model_time=round(time.perf_counter() - t0, 1), gpu=gpu_name(), job=job_id())
                append(out, LABEL_FIELDS, row)
                print(f"[ok] label {setting} dag {i} {m} AUROC {row['auroc']:.4f} cols {F.shape[1]}", flush=True)
            append(Path(a.out_dir) / "dag_label.csv", DAG_FIELDS, dict(log, dataset=setting, split=1))
    print("[done] label", flush=True)
    return 0


# ------------------------------------------------------------------ checks
CASES = [(s, nf, n) for s in range(30) for nf, n in ((K, 64), (20, 128))]


def official_task(a) -> int:
    """Runs the untouched official code (v1 package). gpytorch / ConfigSpace (unused here) are stubbed."""
    import types
    from unittest.mock import MagicMock
    sys.path.insert(0, str(ROOT / "third_party_v1"))
    g = types.ModuleType("gpytorch")
    g.models = types.SimpleNamespace(ExactGP=object)
    sys.modules["gpytorch"] = g
    try:
        import ConfigSpace  # noqa: F401
    except ImportError:
        sys.modules["ConfigSpace"] = MagicMock()
        sys.modules["ConfigSpace.hyperparameters"] = MagicMock()
    import tabpfn
    assert "third_party_v1" in tabpfn.__file__
    from tabpfn.model_configs import get_diff_causal
    from tabpfn.priors import mlp
    from tabpfn.priors.differentiable_prior import DifferentiableHyperparameterList
    res = dict(ranges=np.array(repr(get_diff_causal())))
    for seed, nf, n in CASES:
        seed_all(seed)
        passed, _ = DifferentiableHyperparameterList(get_diff_causal(), embedding_dim=8,
                                                     device=a.device).sample_parameter_object()
        hp = {k: (v() if callable(v) else v) for k, v in passed.items()}
        hp.update(FIXED, is_causal=True)
        x, y, _ = mlp.get_batch(batch_size=1, seq_len=n, num_features=nf, hyperparameters=hp, device=a.device)
        res[f"x_{seed}_{nf}"], res[f"y_{seed}_{nf}"] = x[:, 0].cpu().numpy(), y[:, 0].cpu().numpy()
    np.savez(a.npz, **res)
    return 0


def check1(dev, tmp):
    npz = Path(tmp) / f"official_{dev}.npz"
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mode", "official", "--npz", str(npz), "--device", dev], check=True)
    ref = np.load(npz)
    assert str(ref["ranges"]) == repr(causal_ranges()), "setting ranges differ from get_diff_causal"
    same = nonfin = 0
    for seed, nf, n in CASES:
        seed_all(seed)
        x, y, _, _ = DAG(sample_hp(), nf, dev).forward(n=n)
        x, y = x.cpu().numpy(), y.cpu().numpy()
        if np.isnan(x).any() or np.isnan(y).any():  # official code: x = 0, y = -100
            x[:], y[:] = 0.0, -100
            nonfin += 1
        same += np.array_equal(x, ref[f"x_{seed}_{nf}"]) and np.array_equal(y, ref[f"y_{seed}_{nf}"])
    print(f"[check 1] {dev}: {same}/{len(CASES)} outputs bit-identical to official mlp.py ({nonfin} with NaN)", flush=True)
    return same == len(CASES)


def check23(ds, dev):
    """2: row shuffle / other test patients. 3: slot counts, B1 mask path, label not used."""
    from eval_dag import load
    X, y, S, tr, te = load(ds, 1)
    r = np.random.default_rng(0)
    tr, te = r.choice(tr, 600, replace=False), r.choice(te, 200, replace=False)
    st = lambda i: None if S.shape[1] == 0 else S[i]  # noqa: E731

    def build(tr_, te_, X_):
        s = None if st(tr_) is None else np.concatenate([st(tr_), st(te_)])
        return Tables(prepare(X_, tr_, te_), len(tr_), s, dev)
    p1, p2 = r.permutation(len(tr)), r.permutation(len(te))
    A = build(tr, te, X)
    B = build(tr[p1], te[p2], X)
    X2 = X.copy()
    X2[te] = X2[te] * 7 + 100                                   # wildly different test patients, and fewer of them
    C = build(tr, te[:50], X2)
    ok = True

    def close(a, b):
        return a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and \
            np.nanmax(np.abs(a - b) / (1 + np.abs(a)), initial=0) < 1e-3
    perm = np.concatenate([p1, len(tr) + p2])
    ylab = np.concatenate([y[tr], y[te]])
    for t in TABLES:
        for m in range(1 if t == "R0" else 3):
            if t in ("D1", "D2"):                                # raw nodes, before standardization
                A.make(t, m), B.make(t, m), C.make(t, m)
                assert A.seeds[m] == B.seeds[m] == C.seeds[m]
                raw = [q.one_dag(t, q.seeds[m][0])[1] for q in (A, B, C)]
                rel = lambda a, b: np.max(np.abs(a.astype(float) - b) / np.maximum(np.abs(a).max(0), 1e-30))  # noqa: E731
                s1, s2 = rel(raw[0][perm], raw[1]) < 1e-4, rel(raw[0][:600], raw[2][:600]) < 1e-4
                kc = [constant(q[:600]) for q in raw]
                s1 &= np.array_equal(kc[0], kc[1])
                s2 &= np.array_equal(kc[0], kc[2])
            else:
                a, b, c = A.make(t, m), B.make(t, m), C.make(t, m)
                s1, s2 = close(a[perm], b), close(a[:600], c[:600])
            F = A.make(t, m)
            lab = any(np.array_equal(F[:, j], ylab.astype(np.float32)) for j in range(F.shape[1]))
            if not (s1 and s2) or lab:
                ok = False
            print(f"[check 2] {ds} {t} m{m}: shuffle {'ok' if s1 else 'FAIL'}, test patients "
                  f"{'ok' if s2 else 'FAIL'}, label in table: {lab}", flush=True)
    same = True
    for m in range(8):
        c1, s1, W1, _ = A.windows("B1", m)
        c3, s3, W3, _ = A.windows("B3", m)
        same &= np.array_equal(W1.sum(1), W3.sum(1)) and np.array_equal(c1, c3) and np.array_equal(s1, s3)
        same &= W1.sum(1).min() >= 1
    # scattered code with interval masks must give the interval answers
    orig = A.windows
    a = A.base("B1", 0)
    A.windows = lambda k, m: orig("B1", m)[:3] + (None,)
    b = A.base("B3", 0)
    A.windows = orig
    path = close(a, b)
    print(f"[check 3] {ds}: same sensor, stat and number of slots {same}; scattered code on interval slots = "
          f"interval code {path}", flush=True)
    return ok and same and path


def check4(ds, dev):
    """DAG statistics on a subset (the full numbers are logged by the main runs)."""
    from eval_dag import load
    X, _, _, tr, te = load(ds, 1)
    T = Tables(prepare(X, tr[:1000], te[:200]), 1000, None, dev)
    rows = []
    for m in range(8):
        for kd in ("D1", "D2"):
            T.dag(kd, m)
    rows += T.log
    for i in range(8):
        rows.append(label_dag("official", i, {}, dev)[2])
    for r in rows:
        print(f"[check 4] {ds} {r['kind']:14s} m{r['member']} {r['activation']:8s} L{r['num_layers']} init {r['init_std']:.3g} "
              f"roots {r['n_roots']} seen {r['roots_min']:.0f}/{r['roots_median']:.0f}/{r['roots_max']:.0f} "
              f"const {r['n_const']} l1 values {r['l1_values_median']:.0f} l1 in std {r['l1_in_std']:.3g} "
              f"tanh sat {r['sat_tanh'] if r['sat_tanh'] == '' else round(r['sat_tanh'], 3)} "
              f"relu zero {r['relu_zero'] if r['relu_zero'] == '' else round(r['relu_zero'], 3)} redraws {r['redraws']}",
              flush=True)
    return True


def checks_task(a) -> int:
    import torch
    tmp = os.environ.get("REALDAG_TMP") or str(Path(a.out_dir))
    Path(tmp).mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ok = {f"1 {d}": check1(d, tmp) for d in dict.fromkeys(["cpu", dev])}
    for ds in a.check_datasets.split(","):
        ok[f"2+3 {ds}"] = check23(ds, dev)
        ok[f"4 {ds}"] = check4(ds, dev)
    print("[checks] " + ", ".join(f"{k}: {'PASS' if v else 'FAIL'}" for k, v in ok.items()), flush=True)
    return 0 if all(ok.values()) else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["main", "label", "checks", "official"], required=True)
    p.add_argument("--dataset", choices=["P12", "P19", "PAM"])
    p.add_argument("--split", type=int, default=1)
    p.add_argument("--tables", default=",".join(TABLES))
    p.add_argument("--models", default="tabpfn3,xgboost")
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--r0-pool", type=int, default=1, help="average this many neighbouring steps in R0 (1, 2, 4)")
    p.add_argument("--max-train", type=int, default=0, help="smoke test only")
    p.add_argument("--dags", type=int, default=20, help="label check: DAGs per setting")
    p.add_argument("--check-datasets", default="P12,PAM")
    p.add_argument("--out-dir", default=str(RES / "realdag_parts"))
    p.add_argument("--npz")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    raise SystemExit(dict(main=main_task, label=label_task, checks=checks_task, official=official_task)[args.mode](args))
