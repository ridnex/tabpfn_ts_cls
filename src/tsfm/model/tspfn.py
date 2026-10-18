"""TabPFN-3 with Stage 1b inserted between Stage 1 and Stage 2.

Subclasses the installed `tabpfn` v3 architecture and overrides only
`_process_row_chunk`, the one place where Stage 1 output flows into Stage 2.
Everything else (preprocessing, feature grouping, ICL, decoder, chunked
inference) is the original code, and the original checkpoint loads unchanged.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from tabpfn.architectures.interface import PerformanceOptions
from tabpfn.architectures.tabpfn_v3 import TabPFNV3
from tabpfn.preprocessing.torch.torch_standard_scaler import TorchStandardScaler

from tsfm.amp import amp_dtype
from tsfm.model.encoder import PatchEncoder
from tsfm.model.stage0 import Stage0
from tsfm.model.stage1b import Stage1b
from tsfm.model.parallel import TemporalBranch, aggregate_parallel

DEFAULT_BASE_CKPT = "/ibex/user/zharkyy/tabpfn_models/tabpfn-v3-classifier-v3_default.ckpt"


class DetachedStandardScaler(TorchStandardScaler):
    """TabPFN's column scaler with statistics fitted outside autograd.

    With Stage 0 the inputs carry gradients. A constant column (a filter that
    never fires) has std 0, and backprop through std at 0 gives NaN. Detached
    statistics give the same forward values and a finite, linear gradient.
    """

    @torch.no_grad()
    def fit(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return super().fit(x.detach())


class TabPFNV3TS(TabPFNV3):
    """TabPFN-3 + Stage 1b. `stage1b=None` gives the unmodified model."""

    def __init__(self, *, stage1b: dict[str, Any] | None = None, temporal=None,
                 stage0: dict[str, Any] | None = None, encoder: dict[str, Any] | None = None,
                 **kwargs):
        super().__init__(**kwargs)
        # Encoder replaces Stages 0-2: raw series -> 4 CLS vectors -> Stage 3 (ICL).
        self.encoder_cfg = dict(encoder) if encoder else None
        self.encoder = (PatchEncoder(self.column_aggregator, self.config.embed_dim,
                                     **self.encoder_cfg) if self.encoder_cfg else None)
        if self.encoder is not None and (stage0 or stage1b or temporal is not None):
            raise ValueError("The encoder is tested alone, without Stage 0/1b or the parallel branch")
        # Stage 0 replaces the raw series with fixed-width pattern features.
        self.stage0_cfg = dict(stage0) if stage0 else None
        self.stage0 = Stage0(**self.stage0_cfg) if self.stage0_cfg else None
        if self.stage0 is not None:
            self.standard_scaler = DetachedStandardScaler()
        if self.stage0 is not None and (stage1b or temporal is not None):
            raise ValueError("Stage 0 is tested alone, without Stage 1b or the parallel branch")
        self.stage1b_cfg = dict(stage1b) if stage1b else None
        self.stage1b = (
            Stage1b(self.config.embed_dim, ff_factor=self.config.ff_factor, **self.stage1b_cfg)
            if self.stage1b_cfg
            else None
        )
        if stage1b and temporal is not None:
            raise ValueError("Serial and parallel branches are mutually exclusive")
        self.temporal_cfg = temporal
        self.temporal_enabled = temporal is not None
        self.temporal = (TemporalBranch(self.config.embed_dim,
                        num_gates=len(self.column_aggregator.blocks), **temporal)
                         if temporal is not None else None)

    def forward(self, x, y, **kwargs):
        if self.stage0 is not None:
            if isinstance(x, dict):
                x = x["main"]
            assert not kwargs.get("x_is_test_only"), "Stage 0 needs train rows for scaling"
            num_train = 0 if y is None else y.shape[0]
            x = self.stage0(x, num_train)
        return super().forward(x, y, **kwargs)

    def _stages_0_to_2(self, x_RiBC, y, *, performance_options, return_inducing_hidden,
                       kv_cache, x_is_test_only):
        if self.encoder is None:
            return super()._stages_0_to_2(
                x_RiBC, y, performance_options=performance_options,
                return_inducing_hidden=return_inducing_hidden, kv_cache=kv_cache,
                x_is_test_only=x_is_test_only)
        assert kv_cache is None or kv_cache.is_empty(), "encoder path has no KV cache"
        out = self.encoder(x_RiBC, y.shape[0],
                           recompute=bool(performance_options.force_recompute_layer))
        return out, None, {}

    def _process_row_chunk(
        self,
        x_grouped_chunk_BRjCG,
        y_col_emb,
        chunk_start,
        chunk_end,
        effective_num_train,
        precomputed_hidden,
        save_peak_memory_factor,
        *,
        force_recompute_layer,
        return_inducing_hidden,
        is_full_path,
    ):
        # Same as TabPFNV3._process_row_chunk, plus the Stage 1b call.
        row_chunk_range = chunk_end - chunk_start
        num_train_rows = max(0, min(effective_num_train - chunk_start, row_chunk_range))

        x_emb = self.x_embed(x_grouped_chunk_BRjCG)
        if y_col_emb is not None and num_train_rows > 0:
            y_emb = y_col_emb[:, chunk_start : chunk_start + num_train_rows]
            x_emb[:, :num_train_rows] = x_emb[:, :num_train_rows] + y_emb.unsqueeze(2)

        # Stage 1: per-column distribution embedding.
        x_emb, chunk_hidden = self.feature_distribution_embedder(
            x_BRiCE=x_emb,
            num_train_rows=num_train_rows,
            cached_hidden=precomputed_hidden,
            save_peak_memory_factor=(save_peak_memory_factor if is_full_path else None),
            force_recompute_layer=force_recompute_layer and is_full_path,
            return_hidden=return_inducing_hidden and is_full_path,
        )
        # Stage 1b: local attention across timesteps.
        if self.stage1b is not None:
            x_emb = self.stage1b(x_emb, checkpoint=bool(force_recompute_layer) and is_full_path)
        # Stage 2: per-row aggregation into CLS tokens.
        if self.temporal is not None and self.temporal_enabled:
            row_embedding_chunk = aggregate_parallel(
                self.column_aggregator, x_emb, self.temporal(x_emb), self.temporal.gates,
                recompute=force_recompute_layer and is_full_path)
        else:
            row_embedding_chunk = self.column_aggregator(
                x_BRiCE=x_emb,
                save_peak_memory_factor=save_peak_memory_factor,
                force_recompute_layer=force_recompute_layer and is_full_path,
            )
        return row_embedding_chunk, chunk_hidden


def load_tspfn(
    stage1b: dict[str, Any] | None,
    base_ckpt: str | Path = DEFAULT_BASE_CKPT,
    finetuned_ckpt: str | Path | None = None,
    *, temporal=None, stage0=None, encoder=None,
) -> TabPFNV3TS:
    """Build TabPFNV3TS from the official checkpoint, optionally apply finetuned weights."""
    from tabpfn.model_loading import load_model

    base, _, config, _ = load_model(path=Path(base_ckpt))
    model = TabPFNV3TS(
        config=config, task_type=base.task_type, n_out=base.n_out, stage1b=stage1b,
        temporal=temporal, stage0=stage0, encoder=encoder,
    )
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected, unexpected
    assert all(k.startswith(("stage1b.", "temporal.", "stage0.", "encoder.")) for k in missing), missing
    if model.encoder is not None:  # start the aggregator as the pretrained Stage 2
        model.encoder.aggregator.load_state_dict(model.column_aggregator.state_dict())
    if finetuned_ckpt is not None:
        state = torch.load(finetuned_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
    return model


def load_finetuned(path: str | Path) -> TabPFNV3TS:
    """Load a checkpoint written by train.py (it records its own Stage 1b config)."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    return load_tspfn(state.get("stage1b"), state["base_ckpt"], path,
                      temporal=state.get("temporal"), stage0=state.get("stage0"),
                      encoder=state.get("encoder"))


def ts_ensemble_members(n: int) -> list[tuple[int, float]]:
    """(time shift, amplitude scale) per member. Member 0 is the raw series.

    Feature shuffling — TabPFN's own ensemble trick — would destroy the time
    order Stage 1b relies on, so diversity comes from time-safe views instead.
    """
    base = [(0, 1.0), (1, 1.0), (-1, 1.0), (0, 0.9), (0, 1.1), (2, 1.0), (-2, 1.0), (3, 1.0)]
    return (base * (n // len(base) + 1))[:n]


class TSPFNClassifier:
    """Minimal fit/predict wrapper: raw series in, no feature shuffling.

    Uses the model's own preprocessing only (per-column standardisation), the
    same path as training. `n_estimators > 1` averages over time-safe views.
    """

    def __init__(self, model: TabPFNV3TS, device: str = "cuda", n_estimators: int = 1,
                 member_seeds: bool = False):
        self.model = model.to(device).eval()
        self.device = device
        self.n_estimators = n_estimators
        # Stage 0 only: each member > 0 draws its own random filter bank (seed + i).
        self.member_seeds = member_seeds
        self._banks: dict[int, Stage0] = {}
        if model.temporal is not None and n_estimators != 1:
            raise ValueError("Parallel experiment requires one estimator and no augmentation")

    def fit(self, X, y):
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        self._X = np.asarray(X, dtype=np.float32).reshape(len(y_idx), -1)
        self._y = y_idx
        return self

    @torch.no_grad()
    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32).reshape(len(X), -1)
        x0 = torch.from_numpy(np.concatenate([self._X, X]))[:, None, :].to(self.device)
        y = torch.from_numpy(self._y).float().to(self.device)
        perf = PerformanceOptions(use_chunkwise_inference=True)
        if self.model.stage0 is not None:
            return self._predict_proba_stage0(x0, y, perf)
        if self.model.encoder is not None:
            return self._predict_proba_encoder(x0, y, perf)
        probas = []
        for shift, scale in ts_ensemble_members(self.n_estimators):
            # Roll keeps every value; train and test rows get the same view.
            x = torch.roll(x0, shifts=shift, dims=-1) * scale if (shift or scale != 1.0) else x0
            with torch.autocast("cuda", dtype=amp_dtype(), enabled=self.device == "cuda"):
                logits = self.model(x, y, performance_options=perf)
            logits = logits[:, 0, : len(self.classes_)].float()
            probas.append(torch.softmax(logits, -1))
        return torch.stack(probas).mean(0).cpu().numpy()

    def _predict_proba_stage0(self, x0, y, perf) -> np.ndarray:
        """Stage 0 once, then TabPFN-3 per member on shuffled columns and class ids.

        Stage 0 columns are pattern features, not timesteps, so TabPFN's own
        ensemble trick (feature + class permutation) is safe. Member 0 is the
        identity, so n_estimators=1 matches the single-pass result. With
        `member_seeds`, members > 0 also use a fresh random filter bank.
        """
        feats0 = self.model.stage0(x0, y.shape[0])
        n_cls = len(self.classes_)
        rng = np.random.default_rng(0)
        probas = []
        for i in range(self.n_estimators):
            feats = feats0 if (i == 0 or not self.member_seeds) else self._bank(i)(x0, y.shape[0])
            col = np.arange(feats.shape[-1]) if i == 0 else rng.permutation(feats.shape[-1])
            cls = np.arange(n_cls) if i == 0 else rng.permutation(n_cls)
            y_i = torch.from_numpy(cls).to(self.device)[y.long()].float()
            x_i = feats[..., torch.from_numpy(col).to(self.device)]
            with torch.autocast("cuda", dtype=amp_dtype(), enabled=self.device == "cuda"):
                logits = TabPFNV3.forward(self.model, x_i, y_i, performance_options=perf)
            p = torch.softmax(logits[:, 0, :n_cls].float(), -1)
            probas.append(p[:, torch.from_numpy(cls).to(self.device)])  # back to original ids
        return torch.stack(probas).mean(0).cpu().numpy()

    def _predict_proba_encoder(self, x0, y, perf) -> np.ndarray:
        """Members differ by class-id permutation only (no columns to shuffle)."""
        n_cls = len(self.classes_)
        rng = np.random.default_rng(0)
        probas = []
        for i in range(self.n_estimators):
            cls = torch.from_numpy(np.arange(n_cls) if i == 0 else rng.permutation(n_cls)).to(self.device)
            with torch.autocast("cuda", dtype=amp_dtype(), enabled=self.device == "cuda"):
                logits = self.model(x0, cls[y.long()].float(), performance_options=perf)
            probas.append(torch.softmax(logits[:, 0, :n_cls].float(), -1)[:, cls])
        return torch.stack(probas).mean(0).cpu().numpy()

    def _bank(self, i: int) -> Stage0:
        if i not in self._banks:
            cfg = dict(self.model.stage0_cfg)
            cfg["seed"] = cfg.get("seed", 0) + i
            self._banks[i] = Stage0(**cfg).to(self.device).eval()
        return self._banks[i]

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(1)]
