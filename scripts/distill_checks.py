"""Smoke checks for the hybrid Stage 2 distillation (jobs 2 and 3 of the chain).

    python scripts/distill_checks.py --data  [--config configs/distill_s2.yaml] [--n 64]
    python scripts/distill_checks.py --train-verify [--run distill_smoke]
    python scripts/distill_checks.py --hybrid-check --config configs/distill_v2_smoke.yaml

--data (job 2, V100): draws --n tables per half from the real training data config and
  1. reports shape / NaN share / classes / timing per table   -> runs/distill_data_smoke/tasks.csv
  2. informative filter (teacher acc >= majority + margin, else keep_noise): keep rate >= 0.15 and
     <= 10 s per kept task; kept tasks: teacher not trivial (< 0.98) and not random (> majority + 0.03)
  3. replay: a fresh TabPFN-3 run on the captured input reproduces the teacher (agreement >= 0.98)
  4. exactness: block-local attention with chunk = C equals full attention (max diff < 1e-4)
  5. zero-shot hybrid (chunk 64, no training) vs teacher: MSE / KL / agreement (reported only)
  -> runs/distill_data_smoke/PASSED
--train-verify (job 3, after `tsfm.distill --stop-at 100` + `--resume`): logs, resume, checkpoints,
  loss falls, student checkpoint loads in TabPFNClassifier and predicts on a P12 subset
  -> runs/<run>/PASSED
--hybrid-check (v2 student, before training): Stage 2 inducing and Stage 3 linear attention equal
  explicit reference implementations; the attention-transfer gradient is the same with and without
  gradient checkpointing; zero-shot metrics on a few synthetic tasks (reported); an untrained
  student checkpoint round-trips through StudentClassifier on a P12 subset
  -> runs/<name>/zeroshot.ckpt (for profile_stages.py --student) and runs/<name>/HYBRID_OK
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def fail(msg: str) -> int:
    print(f"[FAIL] {msg}", flush=True)
    return 1


def check_data(args) -> int:
    from tabpfn.architectures.interface import PerformanceOptions
    from tabpfn.model_loading import load_model

    from tsfm.data.tables import TableConfig, TableSampler, informative, teacher_pass
    from tsfm.distill import distill_loss, to_device
    from tsfm.model import hybrid
    out = ROOT / "runs" / "distill_data_smoke"
    out.mkdir(parents=True, exist_ok=True)
    (out / "PASSED").unlink(missing_ok=True)
    cfg = yaml.safe_load(Path(args.config).read_text())
    sampler = TableSampler(TableConfig(**cfg["data"]), "cuda", seed=777)

    rows, caps = [], {"table": [], "ts": []}
    for half, draw in (("table", sampler._table), ("ts", sampler._ts)):
        got, tries = 0, 0
        while got < args.n and tries < 8 * args.n:
            tries += 1
            t0 = time.perf_counter()
            t = draw()
            tg = time.perf_counter() - t0
            if t is None:
                continue
            t0 = time.perf_counter()
            c = teacher_pass(t, seed=tries)
            tt = time.perf_counter() - t0
            acc = float((c.proba.argmax(1) == t.y_test).mean())
            maj = float(np.bincount(t.y_test).max() / len(t.y_test))
            kept = informative(c, sampler.cfg) or sampler.rng.random() < sampler.cfg.keep_noise
            rows.append(dict(half=half, kept=int(kept), kind=t.kind, n_train=len(t.y_train), n_test=len(t.y_test),
                             cols=t.X_train.shape[1], model_cols=c.x.shape[-1],
                             nan=round(float(np.isnan(t.X_train).mean()), 3), classes=c.n_classes,
                             acc=round(acc, 4), majority=round(maj, 4), gen_s=round(tg, 2),
                             teacher_s=round(tt, 2)))
            print("  ".join(f"{k}={v}" for k, v in rows[-1].items()), flush=True)
            if not kept:
                continue
            if len(caps[half]) < 2 and t.X_train.shape[1] > 64:
                caps[half].append(c)
            got += 1
        if got < 0.9 * args.n:
            return fail(f"{half}: only {got}/{args.n} kept tables in {tries} tries")
    with open(out / "tasks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    ok = True
    for half in ("table", "ts"):
        alls = [x for x in rows if x["half"] == half]
        r = [x for x in alls if x["kept"]]
        acc, maj = np.mean([x["acc"] for x in r]), np.mean([x["majority"] for x in r])
        rate = len(r) / len(alls)
        cost = sum(x["gen_s"] + x["teacher_s"] for x in alls) / len(r)
        print(f"[teacher] {half}: kept {len(r)}/{len(alls)} ({rate:.2f})  kept acc {acc:.3f} majority "
              f"{maj:.3f}  all acc {np.mean([x['acc'] for x in alls]):.3f}  cols median "
              f"{np.median([x['cols'] for x in r]):.0f}  cost per kept task {cost:.1f}s", flush=True)
        if not (maj + 0.03 < acc < 0.98):
            ok = fail(f"{half}: teacher accuracy {acc:.3f} is trivial or random (majority {maj:.3f})") == 0
        if rate < 0.15 or cost > 10:
            ok = fail(f"{half}: filter keeps {rate:.2f} of tasks, {cost:.1f}s per kept task (too slow)") == 0

    model, *_ = load_model(path=Path(hybrid.DEFAULT_BASE_CKPT))
    model = model.cuda().eval()
    perf = PerformanceOptions(use_chunkwise_inference=True)
    tc = {"amp": False}
    for half, cs in caps.items():
        for c in cs:
            c = to_device(c, "cuda")
            hybrid.set_hybrid(model, None)
            with torch.no_grad():
                _, m = distill_loss(model, c, perf, tc)
            print(f"[replay] {half} {c.kind} cols={c.x.shape[-1]}  mse={m['mse']:.2e} kl={m['kl']:.2e} "
                  f"agree={m['agree']:.4f}", flush=True)
            if m["agree"] < 0.98:
                ok = fail(f"replay does not reproduce the teacher ({half})") == 0
            # exactness of the block-local path on real Stage 2 inputs
            grab = {}
            attn = model.column_aggregator.blocks[0].attention

            def pre(_m, a, kw):
                grab.setdefault("x", a[0][:256].detach().float())
                grab.setdefault("rope", kw.get("rope"))
            h = attn.register_forward_pre_hook(pre, with_kwargs=True)
            with torch.no_grad():
                model(c.x[:600], c.y[:500], performance_options=perf, **c.kwargs)
            h.remove()
            x = grab["x"]
            with torch.no_grad():
                ref = hybrid._ORIG_FORWARD(attn, x, rope=grab["rope"])
                loc = hybrid.local_attention(attn, x, grab["rope"], 4, x.shape[1] - 4, force=True)
            diff = (ref - loc).abs().max().item()
            print(f"[exact] {half} S={x.shape[1]} max|full - local(chunk=C)| = {diff:.2e}", flush=True)
            if diff > 1e-4:
                ok = fail("block-local attention with chunk = C differs from full attention") == 0
            hybrid.set_hybrid(model, 64)
            with torch.no_grad():
                _, m = distill_loss(model, c, perf, tc)
            print(f"[zero-shot hybrid 64] {half} {c.kind}  mse={m['mse']:.3e} kl={m['kl']:.3e} "
                  f"agree={m['agree']:.4f}", flush=True)
    if not ok:
        return 1
    (out / "PASSED").write_text(time.strftime("%F %T\n"))
    print("[PASSED] data smoke", flush=True)
    return 0


def _ref_inducing(attn, x, rope, n_cls):
    """Explicit Stage 2 landmark attention (einsum + softmax)."""
    from tsfm.model.hybrid import _qkv
    q, k, v = _qkv(attn, x, rope)
    sc = attn.head_dim ** -0.5

    def att(qq, kk, vv):
        w = torch.einsum("bqhd,bkhd->bhqk", qq, kk).mul(sc).softmax(-1)
        return torch.einsum("bhqk,bkhd->bqhd", w, vv)
    qi = attn.tsfm_inducing[None].expand(x.shape[0], -1, -1, -1)
    kc, vc = k[:, n_cls:], v[:, n_cls:]
    k_lm, v_lm = att(qi, kc, kc), att(qi, kc, vc)
    o_cls = att(q[:, :n_cls], k, v)
    o_col = att(q[:, n_cls:], torch.cat([k[:, :n_cls], k_lm], 1), torch.cat([v[:, :n_cls], v_lm], 1))
    B, S, _ = x.shape
    return attn.out_projection(torch.cat([o_cls, o_col], 1).reshape(B, S, -1))


def _ref_linear(a, x, N):
    """Explicit Stage 3 linear attention: rows of phi(Q) phi(K)^T normalised, times V."""
    from tsfm.model.hybrid import phi
    B, R, _ = x.shape
    H, D = a.num_heads, a.head_dim
    q = a.q_projection(x).view(B, R, H, D)
    q = a.softmax_scaling_layer(q, N)
    k = a.k_projection(x[:, :N]).view(B, N, H, D)
    v = a.v_projection(x[:, :N]).view(B, N, H, D)
    fq, fk = phi(q, a.tsfm_phi_q), phi(k, a.tsfm_phi_k)
    fk_te = fk[:, :, :1].expand(-1, -1, H, -1)
    w_tr = torch.einsum("brhf,bnhf->bhrn", fq[:, :N], fk)
    w_te = torch.einsum("brhf,bnhf->bhrn", fq[:, N:], fk_te)
    o_tr = torch.einsum("bhrn,bnhd->brhd", w_tr / w_tr.sum(-1, keepdim=True), v)
    o_te = torch.einsum("bhrn,bnhd->brhd", w_te / w_te.sum(-1, keepdim=True),
                        v[:, :, :1].expand(-1, -1, H, -1))
    return a.out_projection(torch.cat([o_tr, o_te], 1).reshape(B, R, H * D))


def check_hybrid(args) -> int:
    from tabpfn.architectures.interface import PerformanceOptions

    from tsfm.data.tables import TableConfig, TableSampler, sample_captured
    from tsfm.distill import distill_loss, load_student, to_device, trainable
    from tsfm.model import hybrid
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = ROOT / "runs" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "HYBRID_OK").unlink(missing_ok=True)
    torch.manual_seed(0)
    student = load_student(cfg).cuda().eval()
    ok = True

    # 1. exactness against explicit references (fp32)
    agg = student.column_aggregator
    for i in cfg["hybrid"]["s2"]["blocks"]:
        attn = agg.blocks[i].attention
        x = torch.randn(5, agg.num_cls_tokens + 80, agg.embed_dim, device="cuda")
        with torch.no_grad():
            got = hybrid.inducing_attention(attn, x, agg.rope, agg.num_cls_tokens)
            ref = _ref_inducing(attn, x, agg.rope, agg.num_cls_tokens)
        d = (got - ref).abs().max().item() / ref.abs().max().item()
        print(f"[exact] stage 2 block {i} inducing vs reference: rel max diff {d:.2e}", flush=True)
        ok &= d < 1e-4
    lin = [i for i in range(len(student.icl_blocks)) if i not in cfg["hybrid"]["s3"]["full_layers"]]
    a = student.icl_blocks[lin[0]].icl_attention
    x = torch.randn(1, 300, student.icl_emsize, device="cuda")
    with torch.no_grad():
        a.tsfm_phi_q.add_(0.3 * torch.randn_like(a.tsfm_phi_q))  # off identity, then restored
        got, _ = a(x, 200)
        ref = _ref_linear(a, x, 200)
        a.tsfm_phi_q.copy_(torch.eye(a.head_dim, a.tsfm_phi_q.shape[-1], device="cuda").expand_as(a.tsfm_phi_q))
    d = (got - ref).abs().max().item() / ref.abs().max().item()
    print(f"[exact] stage 3 layer {lin[0]} linear vs reference (train + test rows): rel max diff {d:.2e}",
          flush=True)
    ok &= d < 1e-4
    if cfg["hybrid"].get("s1"):  # Stage 1: own path with the teacher's points == original
        blk = student.feature_distribution_embedder.layers[0]
        x = torch.randn(6, 300, blk.inducing_vectors.shape[1], device="cuda")
        with torch.no_grad():
            ref = hybrid._ORIG_INDUCED(blk, x, 200)
            ind1 = blk.tsfm_ind1.detach().clone()
            blk.tsfm_ind1.data = blk.inducing_vectors.detach().float().clone()
            got = blk._induced_attention(x, 200)
            d = (got - ref).abs().max().item() / ref.abs().max().item()
            dup = blk.inducing_vectors.detach().clone()  # duplicated points merge exactly
            blk.inducing_vectors.data = dup[::2].repeat_interleave(2, 0)
            ref2 = hybrid._ORIG_INDUCED(blk, x, 200)
            blk.tsfm_ind1.data = hybrid._merge_pairs(blk.inducing_vectors)
            d2 = (blk._induced_attention(x, 200) - ref2).abs().max().item() / ref2.abs().max().item()
            blk.inducing_vectors.data, blk.tsfm_ind1.data = dup, ind1
        print(f"[exact] stage 1 path vs original: rel max diff {d:.2e}; merged duplicate pairs: "
              f"{d2:.2e}; points {blk.tsfm_ind1.shape[0]} (teacher {dup.shape[0]})", flush=True)
        ok &= d < 1e-4 and d2 < 1e-4
    names = [n for n, _ in student.named_parameters() if trainable(n, cfg)]
    print(f"[params] {len(names)} trainable tensors, e.g. {names[:2]} ... {names[-2:]}", flush=True)

    # 2. a few small synthetic tasks: zero-shot metrics, transfer gradient with / without checkpointing
    sampler = TableSampler(TableConfig(**cfg["data"]), "cuda", seed=4242)
    tasks = [sample_captured(sampler, seed=i)[0] for i in range(4)]
    tc = {**cfg["train"], "amp": False}
    for c in tasks:
        with torch.no_grad():
            _, m = distill_loss(student, to_device(c, "cuda"), PerformanceOptions(), tc)
        print(f"[zero-shot] {c.kind} x={tuple(c.x.shape)}  mse={m['mse']:.3e} kl={m['kl']:.3e} "
              f"agree={m['agree']:.4f}", flush=True)
    c = to_device(tasks[0], "cuda")
    rc = student.inference_row_chunk_size  # row-chunked inference (large tables) == full path
    student.inference_row_chunk_size = 256
    with torch.no_grad():
        o_full = student(c.x, c.y, performance_options=PerformanceOptions(), **c.kwargs)
        o_chunk = student(c.x, c.y, performance_options=PerformanceOptions(use_chunkwise_inference=True),
                          **c.kwargs)
    student.inference_row_chunk_size = rc
    d = ((o_chunk - o_full).abs().max() / o_full.abs().max()).item()
    print(f"[exact] row-chunked inference vs full path (x={tuple(c.x.shape)}): rel max diff {d:.2e}", flush=True)
    ok &= d < 1e-3
    grads = []
    for ckpt in (False, True):
        student.zero_grad(set_to_none=True)
        torch.manual_seed(1)
        loss, m = distill_loss(student, c, PerformanceOptions(force_recompute_layer=ckpt), tc)
        loss.backward()
        g = [a.tsfm_phi_q.grad.flatten(), a.tsfm_phi_k.grad.flatten()]
        if cfg["hybrid"].get("s1"):
            g.append(student.feature_distribution_embedder.layers[0].tsfm_ind1.grad.flatten())
        grads.append(torch.cat(g))
        print(f"[grad] checkpoint={ckpt} at={m['at']:.4e} |grad phi (+ stage 1 points)|={grads[-1].norm():.3e}",
              flush=True)
    student.zero_grad(set_to_none=True)
    cos = torch.nn.functional.cosine_similarity(grads[0], grads[1], 0).item()
    print(f"[grad] gradient cos(no checkpoint, checkpoint) = {cos:.5f}", flush=True)
    ok &= bool(grads[0].norm() > 0) and cos > 0.999

    # 3. untrained student checkpoint through the official classifier
    zs = out / "zeroshot.ckpt"
    hybrid.save_student(student, zs, extra={"step": 0, "note": "untrained v2 student"})
    import eval_pyr
    from sklearn.metrics import roc_auc_score

    from tsfm.model.intervals import STATS, interval_features, sample_questions
    d = np.load(ROOT / "data/raindrop_p12/p12_raindrop.npz")
    tr, te = d["s1_train"][:800], d["s1_test"][:400]
    X, y = eval_pyr.nan_pool(d["X"], 2048), d["y"]
    q = sample_questions(X.shape[1], X.shape[2], 512, np.random.default_rng(0), len(STATS))
    Ftr, Fte = interval_features(X[tr], q), interval_features(X[te], q)
    eval_pyr.STUDENT = str(zs)
    clf = eval_pyr.tabpfn(0, True).fit(Ftr, y[tr])
    m0 = clf.models_[0]
    same = all(torch.equal(v.cpu(), student.state_dict()[k].cpu()) for k, v in m0.state_dict().items()
               if "tsfm_" in k)
    n_lin = sum(bool(getattr(b.icl_attention, "_tsfm_linear", False)) for b in m0.icl_blocks)
    p = clf.predict_proba(Fte)
    print(f"[classifier] new weights restored={same}  linear layers={n_lin}  finite={np.isfinite(p).all()}  "
          f"P12 subset AUROC (untrained) {roc_auc_score(y[te], p[:, 1]):.3f}", flush=True)
    n_s1 = sum(bool(getattr(b, "_tsfm_s1", False)) for b in m0.feature_distribution_embedder.layers)
    print(f"[classifier] stage 1 hybrid blocks={n_s1}", flush=True)
    ok &= same and n_lin == len(lin) and bool(np.isfinite(p).all())
    ok &= n_s1 == (len(m0.feature_distribution_embedder.layers) if cfg["hybrid"].get("s1") else 0)
    if not ok:
        return fail("hybrid check")
    (out / "HYBRID_OK").write_text(time.strftime("%F %T\n"))
    print("[PASSED] hybrid check", flush=True)
    return 0


def check_train(args) -> int:
    run = ROOT / "runs" / args.run
    (run / "PASSED").unlink(missing_ok=True)
    tl = list(csv.DictReader(open(run / "train_log.csv")))
    vl = list(csv.DictReader(open(run / "val_log.csv")))
    steps = [int(r["step"]) for r in tl]
    if steps != list(range(10, 201, 10)):
        return fail(f"train_log steps {steps[:3]}..{steps[-3:]} (expected 10..200, one run + resume)")
    if [int(r["step"]) for r in vl] != [0, 100, 200]:
        return fail(f"val_log steps {[r['step'] for r in vl]} (expected 0, 100, 200)")
    for f in ("best.ckpt", "probe.ckpt", "final.ckpt", "last.pt", "val_set.pt"):
        if not (run / f).exists():
            return fail(f"missing {f}")
    tcfg = yaml.safe_load((run / "config.yaml").read_text())["train"]
    if tcfg.get("snapshot_h") and not list(run.glob("snap_*h.ckpt")):
        return fail("snapshot_h set but no snap_*h.ckpt written")
    kl0 = np.mean([float(r["kl"]) for r in tl[:3]])
    kl1 = np.mean([float(r["kl"]) for r in tl[-3:]])
    sel = f"val_{tcfg.get('select', 'kl')}"  # the run's selection metric must fall
    v0, v1 = float(vl[0][sel]), float(vl[-1][sel])
    print(f"[loss] train kl {kl0:.4e} -> {kl1:.4e}   {sel} {v0:.4e} -> {v1:.4e}   "
          f"val agree {vl[0]['val_agree']} -> {vl[-1]['val_agree']}", flush=True)
    if args.finetune:  # trained init: the metric need not fall in 200 steps, only must not blow up
        if not v1 < 1.05 * v0:
            return fail(f"{sel} rose > 5% (fine-tune smoke)")
    elif not v1 < v0:
        return fail(f"{sel} did not fall")
    batch = yaml.safe_load((run / "config.yaml").read_text())["train"]["batch"]
    skipped = sum(int(r["skipped"]) for r in tl if r["step"] in ("100", "200"))  # per-process counters
    print(f"[skips] {skipped} of {200 * batch} tasks", flush=True)
    if skipped > args.max_skip * 200 * batch:
        return fail(f"{skipped} tasks skipped (nonfinite loss / OOM) > {args.max_skip:.0%}")

    # the student checkpoint in the official classifier, on a small P12 subset
    import eval_pyr
    from sklearn.metrics import roc_auc_score

    from tsfm.model.intervals import STATS, interval_features, sample_questions
    d = np.load(ROOT / "data/raindrop_p12/p12_raindrop.npz")
    tr, te = d["s1_train"][:800], d["s1_test"][:400]
    X, y = eval_pyr.nan_pool(d["X"], 2048), d["y"]
    q = sample_questions(X.shape[1], X.shape[2], 512, np.random.default_rng(0), len(STATS))
    Ftr, Fte = interval_features(X[tr], q), interval_features(X[te], q)
    eval_pyr.STUDENT = str(run / "best.ckpt")
    clf = eval_pyr.tabpfn(0, True).fit(Ftr, y[tr])
    if clf.uses_meta():  # v4 Phase 2: the column metadata path as in eval_pyr.run_interval
        from tsfm.model.hybrid import interval_meta
        clf.set_meta(Ftr, interval_meta(q, X.shape[2], np.random.default_rng(10_000)))
        print(f"[meta] known model columns per member: {[int((m[0, :, 0] >= 0).sum()) for m in clf._tsfm_meta]}"
              f" of {[m.shape[1] for m in clf._tsfm_meta]}", flush=True)
    hyb = [m._hybrid_cfg for m in clf.models_]
    p = clf.predict_proba(Fte)
    auc = roc_auc_score(y[te], p[:, 1])
    print(f"[classifier] student hybrid={hyb}  P12 subset AUROC {auc:.3f}", flush=True)
    if not all(hyb) or not np.isfinite(p).all() or auc < 0.6:
        return fail("student checkpoint does not work in TabPFNClassifier")
    (run / "PASSED").write_text(time.strftime("%F %T\n"))
    print("[PASSED] distill smoke", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data", action="store_true")
    p.add_argument("--train-verify", action="store_true")
    p.add_argument("--hybrid-check", action="store_true")
    p.add_argument("--config", default=str(ROOT / "configs/distill_s2.yaml"))
    p.add_argument("--n", type=int, default=64, help="--data: tables per half")
    p.add_argument("--run", default="distill_smoke")
    p.add_argument("--finetune", action="store_true",
                   help="--train-verify: run starts from a trained ckpt; selection metric may rise <= 5%%")
    p.add_argument("--max-skip", type=float, default=0.01,
                   help="--train-verify: max share of skipped tasks (nonfinite loss / OOM)")
    args = p.parse_args()
    if args.data:
        return check_data(args)
    if args.train_verify:
        return check_train(args)
    if args.hybrid_check:
        return check_hybrid(args)
    p.error("choose --data or --train-verify")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
