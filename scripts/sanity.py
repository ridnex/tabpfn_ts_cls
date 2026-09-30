"""Checks before training (needs a GPU).

1. TabPFNV3TS (Stage 1b at init) gives the same output as the original model.
2. Stage 1b gets gradients; one train step works.
3. Each generator: speed, sizes, class balance, and example plots.
4. Peak memory of forward+backward on the largest allowed task.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from tabpfn.architectures.interface import PerformanceOptions  # noqa: E402
from tabpfn.model_loading import load_model  # noqa: E402

from tsfm.data.common import DataConfig, Meta, Rng, finalize  # noqa: E402
from tsfm.data.sampler import TaskSampler  # noqa: E402
from tsfm.model.tspfn import DEFAULT_BASE_CKPT, load_tspfn  # noqa: E402
from tsfm.train import task_loss  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "runs" / "sanity"
OUT.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda")
S1B = {"window": 32, "num_layers": 1, "nhead": 8, "rope_base": 10000}


def check_equivalence() -> None:
    base, *_ = load_model(path=Path(DEFAULT_BASE_CKPT))
    base = base.to(DEV).eval()
    ts = load_tspfn(S1B).to(DEV).eval()
    g = torch.Generator(device=DEV).manual_seed(0)
    for R, C in [(200, 64), (300, 257), (3000, 100)]:  # last one uses row chunking
        x = torch.randn(R, 1, C, device=DEV, generator=g)
        y = torch.randint(0, 3, (R // 2,), device=DEV, generator=g).float()
        with torch.no_grad():
            a = base(x, y)
            b = ts(x, y)
        diff = (a - b).abs().max().item()
        print(f"[equiv] R={R} C={C}  max|diff|={diff:.2e}", flush=True)
        assert diff < 1e-4, "Stage 1b at init should be the identity"


def check_train_step() -> None:
    model = load_tspfn(S1B).to(DEV).train()
    sampler = TaskSampler(DataConfig(), DEV, seed=1)
    task = sampler.sample()
    loss, acc = task_loss(model, task, PerformanceOptions(force_recompute_layer=True))
    loss.backward()
    g_s1b = sum(p.grad.norm().item() for n, p in model.named_parameters()
                if n.startswith("stage1b.") and p.grad is not None)
    print(f"[train] loss={loss.item():.4f} acc={acc:.3f}  |grad stage1b|={g_s1b:.3e}", flush=True)
    assert torch.isfinite(loss) and g_s1b > 0


def check_generators() -> None:
    for name in ["shapes", "signals", "labeler"]:
        cfg = DataConfig(generators={name: 1.0})
        sampler = TaskSampler(cfg, DEV, seed=2)
        torch.cuda.synchronize()
        t0 = time.time()
        tasks = [sampler.sample() for _ in range(50)]
        torch.cuda.synchronize()
        dt = (time.time() - t0) / 50
        rows = [len(t.y_train) + len(t.y_test) for t in tasks]
        lens = [t.x_train.shape[1] for t in tasks]
        ks = [t.n_classes for t in tasks]
        print(f"[gen] {name:8s} {dt * 1000:6.1f} ms/task  rows {min(rows)}-{max(rows)}  "
              f"len {min(lens)}-{max(lens)}  classes {min(ks)}-{max(ks)}", flush=True)
        plot_examples(name, tasks[:4])


def plot_examples(name: str, tasks) -> None:
    fig, axes = plt.subplots(len(tasks), 3, figsize=(12, 2.2 * len(tasks)), squeeze=False)
    for i, t in enumerate(tasks):
        for c in range(min(3, t.n_classes)):
            ax = axes[i, c]
            idx = (t.y_train == c).nonzero().squeeze(1)[:3].tolist()
            for j in idx:
                ax.plot(t.x_train[j].cpu(), lw=0.8)
            ax.set_title(f"task {i} ({t.n_classes} cls, L={t.x_train.shape[1]}) class {c}",
                         fontsize=8)
            ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(OUT / f"examples_{name}.png", dpi=110)
    plt.close(fig)


def check_memory() -> None:
    model = load_tspfn(S1B).to(DEV).train()
    cfg = DataConfig()
    rng = Rng(3, DEV)
    for L in [1024, 150]:
        R = cfg.max_cells // L if L == 1024 else cfg.max_rows
        meta = Meta(R, L, 10, torch.full((10,), 0.1, device=DEV))
        y = torch.multinomial(meta.class_probs, R, replacement=True, generator=rng.g)
        x = torch.randn(R, L, device=DEV, generator=rng.g)
        task = finalize(x, y, cfg, rng, "mem")
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        loss, _ = task_loss(model, task, PerformanceOptions(force_recompute_layer=True))
        loss.backward()
        torch.cuda.synchronize()
        print(f"[mem] R={R} L={L}  peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB  "
              f"fwd+bwd {time.time() - t0:.2f}s", flush=True)
        model.zero_grad(set_to_none=True)


if __name__ == "__main__":
    check_equivalence()
    check_train_step()
    check_generators()
    check_memory()
    print(f"[ok] plots in {OUT}")
