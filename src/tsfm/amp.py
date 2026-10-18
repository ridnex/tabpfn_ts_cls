"""Mixed-precision dtype per GPU: bf16 on Ampere+ (A100), fp16 on older GPUs (V100).

fp16 needs loss scaling during training (torch.amp.GradScaler); bf16 does not.
"""
from __future__ import annotations

import functools

import torch


@functools.cache
def amp_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16
