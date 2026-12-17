"""UniShape (AAAI-26, github qianlima-lab/UniShape) encoders with the released checkpoints; one series -> one 128-d
class token. The repo imports timm / fastai for 3 small helpers only: they are stubbed here (not installed)."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

SRC = Path("/ibex/user/zharkyy/third_party_src/UniShape")


def _stubs() -> None:
    class Module(nn.Module):  # fastai.Module: nn.Module whose __init__ runs automatically
        def __new__(cls, *a, **k):
            o = super().__new__(cls)
            nn.Module.__init__(o)
            return o
    def init_linear(m, act_func=None, init="auto", bias_std=0.01):  # fastai.layers.init_linear, act_func None
        if getattr(m, "bias", None) is not None and bias_std is not None:
            nn.init.normal_(m.bias, 0, bias_std) if bias_std else nn.init.zeros_(m.bias)
        if init == "auto":
            nn.init.kaiming_uniform_(m.weight)
    mods = {n: types.ModuleType(n) for n in ("timm", "timm.models", "timm.models.layers", "fastai", "fastai.basics")}
    mods["timm.models.layers"].trunc_normal_ = nn.init.trunc_normal_
    mods["fastai.basics"].__dict__.update(Module=Module, init_linear=init_linear, noop=lambda x, *a, **k: x, nn=nn, torch=torch)
    sys.modules.update(mods)


def _load(m: nn.Module, f: str) -> nn.Module:
    """their util.load_pretrained_model: keep keys with matching names and shapes."""
    sd = torch.load(SRC / "pretrained_model_ckpt" / f, map_location="cpu", weights_only=True)["state_dict"]
    for k in list(sd):
        if k.startswith("backbone.") and not k.startswith("backbone.fc."):
            sd[k[len("backbone."):]] = sd[k]
        if k.startswith("backbone.") or k.startswith("fc."):
            del sd[k]
    own = m.state_dict()
    ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape and not k.endswith("pos_encoder.pe")}
    miss = sorted({k.split(".")[0] for k in own if k not in ok})
    m.load_state_dict(ok, strict=False)
    print(f"  UniShape {f}: {len(ok)}/{len(own)} tensors loaded; not loaded (random): {miss}", flush=True)
    return m


def build(kind: str, scale_len: int) -> nn.Module:
    """kind 'zeroshot' / 'finetune'; returns a module (m, 1, 512) -> (m, 128)."""
    _stubs()
    if not torch.cuda.is_available():  # their TransformerEnc calls .cuda() (CPU smoke tests only)
        torch.Tensor.cuda = lambda s, *a, **k: s
    sys.path.insert(0, str(SRC))
    cfg = types.SimpleNamespace(window_size=16, stride=16)
    kw = dict(config=cfg, series_size=512, in_channels=128, window_emb_dim=128, out_channels=2, window_size=16, stride=16,
              scale_len=scale_len)
    if kind == "zeroshot":
        from models.unishapemodel_zeroshot import UniShapeModel
        return _load(UniShapeModel(**kw, shape_alpha=0.01, shape_sparse_ratio=0.6), "unishape_checkpoint_zeroshot.pth")
    from models.unishapemodel_finetune import UniShapeModel

    class Enc(UniShapeModel):  # their forward up to the class token (before the label-dependent losses)
        def forward(self, x):
            i = self.scale_len - 1
            e = (self.unit_scale_list if i == 4 else self.unit_scale_list_finetune)[i](x)
            t = self.inceptime_token(e.permute(0, 2, 1)).permute(0, 2, 1)
            t = self.act_gelu_inc(self.drop_token(self.layer_norm_inc(t)))
            c = (t * self.attention_head(t)).mean(1).unsqueeze(1)
            return self.transformer_enc(e.squeeze(1), cls_token_in=c)[0]
    return _load(Enc(**kw, pre_training=False, shape_alpha=0.01, shape_ratio=0.6), "unishape_checkpoint_finetune.pth")
