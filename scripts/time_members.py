"""Same-node per-member timing of the interval method (as scripts/eval_pyr.py run_interval):
teacher vs student checkpoints, each member split into
  feat     interval features (CPU)
  build    classifier construction + fit (incl. the preset probe fit and, for a student, the
           checkpoint load + hybrid switch); students run twice: [nocache] = reload + re-switch
           every fit (old behaviour), [cache] = hybrid.STUDENT_CACHE (read once, switch once)
  meta     set_meta (v4 Phase 2 column-metadata probe)
  forward  model forward passes inside predict_proba (CUDA-synchronised hooks)
  prep     rest of predict_proba (TabPFN preprocessing, transfers, ensembling)
  --dataset Taxi (PYRREGULAR) or P12 / P19 / PAM (Raindrop split 1 + static columns).
  sbatch --gres=gpu:a100:1 --wrap '... time_members.py --dataset Taxi --members 3 \
         --models teacher,runs/distill_v4p2/best.ckpt'"""
from __future__ import annotations

import argparse
import csv
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_pyr  # noqa: E402
from tsfm.model.intervals import STATS, interval_features, sample_questions  # noqa: E402


def sync() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def time_model(name: str, Xtr, ytr, Xte, members: int, k: int, static=None,
               cache: bool = True) -> list[dict]:
    from tsfm.model import hybrid
    hybrid.STUDENT_CACHE = cache  # False: student checkpoint reloaded / re-switched every fit
    eval_pyr.STUDENT = None if name == "teacher" else name
    label = name if name == "teacher" else f"{name}[{'cache' if cache else 'nocache'}]"
    C, L = Xtr.shape[1:]
    rows = []
    for i in range(members):
        r = {"model": label, "member": i}
        t = time.perf_counter()
        q = sample_questions(C, L, k, np.random.default_rng(i), len(STATS))
        Ftr, Fte = interval_features(Xtr, q), interval_features(Xte, q)
        n_q = Ftr.shape[1]
        Ftr, Fte = eval_pyr.add_static(Ftr, Fte, SimpleNamespace(static=static))
        r["feat"] = time.perf_counter() - t
        t = sync()
        clf = eval_pyr.tabpfn(i, all_features=True).fit(Ftr, ytr)
        r["build"] = sync() - t
        t = sync()
        if getattr(clf, "uses_meta", lambda: False)():
            from tsfm.model.hybrid import interval_meta
            clf.set_meta(Ftr, interval_meta(q, L, np.random.default_rng(10_000 + i),
                                                  Ftr.shape[1] - n_q))
        r["meta"] = sync() - t
        fwd, n_fwd, t_in = [0.0], [0], {}

        def pre(m, *_a, **_k):
            t_in[id(m)] = sync()

        def post(m, *_a, **_k):
            fwd[0] += sync() - t_in.pop(id(m))
            n_fwd[0] += 1
        hs = [h for m in clf.models_ for h in (m.register_forward_pre_hook(pre),
                                                 m.register_forward_hook(post))]
        t = sync()
        eval_pyr.predict_proba(clf, Fte)
        total = sync() - t
        for h in hs:
            h.remove()
        r.update(forward=fwd[0], prep=total - fwd[0], predict=total, n_forward=n_fwd[0],
                 member_total=r["feat"] + r["build"] + r["meta"] + total)
        print("  " + "  ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}"
                               for k, v in r.items()), flush=True)
        rows.append(r)
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="Taxi")
    p.add_argument("--members", type=int, default=3)
    p.add_argument("--k", type=int, default=512)
    p.add_argument("--models", default="teacher,runs/distill_v4p2/best.ckpt")
    p.add_argument("--out", default=str(ROOT / "results" / "time_members.csv"))
    args = p.parse_args()
    static = None
    if args.dataset in ("P12", "P19", "PAM"):  # Raindrop split 1 + static columns (eval_raindrop.py)
        from eval_raindrop import npz_path
        d = np.load(npz_path(args.dataset))
        tr, te = d["s1_train"], d["s1_test"]
        Xtr, ytr, Xte = d["X"][tr], d["y"][tr], d["X"][te]
        static = (d["static"][tr], d["static"][te]) if d["static"].shape[1] else None
    else:
        Xtr, ytr, Xte, _ = eval_pyr.load(args.dataset)
    _, ytr = np.unique(ytr, return_inverse=True)
    Xtr, Xte = eval_pyr.nan_pool(Xtr, 2048), eval_pyr.nan_pool(Xte, 2048)
    gpu, host = torch.cuda.get_device_name(0), socket.gethostname()
    print(f"[data] {args.dataset} {Xtr.shape} / {Xte.shape}  {gpu} {host}", flush=True)
    rows = []
    for name in args.models.split(","):  # students: without, then with the checkpoint cache
        for cache in ((True,) if name == "teacher" else (False, True)):
            print(f"== {name} cache={cache}", flush=True)
            rows += [{**r, "dataset": args.dataset, "gpu": gpu, "host": host}
                     for r in time_model(name, Xtr, ytr, Xte, args.members, args.k, static, cache)]
    out = Path(args.out)
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    print("\n== mean per member (member 0 includes cold start)")
    for name in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == name]
        print(f"{name:48s} " + "  ".join(
            f"{k}={np.mean([r[k] for r in rs]):.1f}" for k in
            ("feat", "build", "meta", "forward", "prep", "member_total")), flush=True)


if __name__ == "__main__":
    main()
