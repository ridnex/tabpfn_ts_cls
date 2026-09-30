"""GPU preflight for the Stage 0 experiment. Exits non-zero on any failure.

1. Stage 0: shape, shift behaviour, only trainable filters get gradients.
2. Largest allowed task: forward+backward with everything trainable (Phase B), peak memory.
3. Checkpoint round-trip through load_finetuned + TSPFNClassifier.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from tabpfn.architectures.interface import PerformanceOptions

from tsfm.data.common import DataConfig, Meta, Rng, finalize
from tsfm.model.tspfn import DEFAULT_BASE_CKPT, TSPFNClassifier, load_finetuned, load_tspfn
from tsfm.stage0_train import configure_phase
from tsfm.train import task_loss

ROOT = Path(__file__).resolve().parents[1]


def check_stage0(cfg):
    model = load_tspfn(None, stage0=cfg["stage0"]).cuda().train()
    s0 = model.stage0
    x = 0.1 * torch.randn(40, 1, 300, device="cuda")
    x[:, 0, 50:80] += 3 * torch.hann_window(30, device="cuda")
    f, fs = s0(x, 30), s0(torch.roll(x, 120, -1), 30)
    assert f.shape == (40, 1, s0.n_columns), f.shape
    d = (f - fs).abs().view(40, -1, 4).mean((0, 1)).tolist()
    print(f"[stage0] cols={s0.n_columns}  shift |diff| PPV/MPV/MIPV/LSPV = "
          + " ".join(f"{v:.3f}" for v in d), flush=True)
    assert d[2] > d[0], "MIPV should move with position more than PPV"
    f.sum().backward()
    assert s0.w_trainable.grad is not None and s0.w_trainable.grad.abs().sum() > 0
    assert "w_random" in dict(s0.named_buffers()), "random filters must be buffers"


def check_memory(cfg):
    model = load_tspfn(None, stage0=cfg["stage0"]).cuda().train()
    tc = cfg["train"]
    configure_phase(model, "B", tc)
    dc = DataConfig(**cfg["data"])
    rng = Rng(0, torch.device("cuda"))
    for L in (dc.max_len, 64):
        R = min(dc.max_rows, dc.max_cells // dc.width, dc.max_series_cells // L)
        meta = Meta(R, L, 10, torch.full((10,), 0.1, device="cuda"))
        y = torch.multinomial(meta.class_probs, R, replacement=True, generator=rng.g)
        task = finalize(torch.randn(R, L, device="cuda", generator=rng.g), y, dc, rng, "mem")
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        loss, _ = task_loss(model, task, PerformanceOptions(force_recompute_layer=True))
        loss.backward()
        torch.cuda.synchronize()
        bad = [n for n, q in model.named_parameters()
               if q.grad is not None and not torch.isfinite(q.grad).all()]
        assert not bad, f"nonfinite gradients: {bad[:5]}"
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"[mem] rows={R} L={L} cols={dc.width}  peak {peak:.1f} GB  "
              f"fwd+bwd {time.time() - t0:.2f}s", flush=True)
        assert peak < 70, "too close to 80 GB"
        model.zero_grad(set_to_none=True)


def check_roundtrip(cfg, tmp: Path):
    model = load_tspfn(None, stage0=cfg["stage0"])
    with torch.no_grad():
        model.stage0.w_trainable.add_(0.01)  # make it differ from init
    torch.save({"model": model.state_dict(), "stage0": model.stage0_cfg, "stage1b": None,
                "base_ckpt": DEFAULT_BASE_CKPT, "step": 0}, tmp)
    loaded = load_finetuned(tmp)
    assert torch.equal(loaded.stage0.w_trainable, model.stage0.w_trainable)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 100)).astype(np.float32)
    y = np.repeat(["a", "b", "c"], 20)
    X[y == "b", 30:40] += 3
    clf = TSPFNClassifier(loaded).fit(X[::2], y[::2])
    acc = (clf.predict(X[1::2]) == y[1::2]).mean()
    print(f"[roundtrip] ok, toy acc={acc:.2f}", flush=True)
    tmp.unlink()


if __name__ == "__main__":
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
    check_stage0(cfg)
    check_memory(cfg)
    check_roundtrip(cfg, ROOT / "runs" / f"roundtrip_{cfg['data']['width']}.pt")
    print("[checks] PASSED", flush=True)
