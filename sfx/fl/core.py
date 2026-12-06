"""Federated-learning building blocks: which parameters are shared, and weighted averaging."""
from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn

METHODS = ("fedavg", "fedper", "fedbn", "ditto")


def bn_keys(model: nn.Module) -> set:
    keys = set()
    for name, m in model.named_modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            for p in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                keys.add(f"{name}.{p}")
    return keys


def shared_keys(model: nn.Module, method: str) -> List[str]:
    """State-dict keys that are averaged across clients. The rest stay personal.
    fedavg / ditto : everything is shared (Ditto's personal model is a separate copy)
    fedper         : everything except the classification head (and site embedding)
    fedbn          : everything except BatchNorm parameters and statistics"""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    keys = list(model.state_dict().keys())
    if method == "fedper":
        keys = [k for k in keys if not (k.startswith("head.") or k.startswith("site_emb."))]
    elif method == "fedbn":
        skip = bn_keys(model)
        keys = [k for k in keys if k not in skip]
    return keys


def aggregate(states: Sequence[Dict[str, torch.Tensor]], weights: Sequence[float], keys: Sequence[str]) -> Dict[str, torch.Tensor]:
    """Weighted average of the listed keys. Non-float tensors (e.g. BatchNorm counters) are copied from the first client."""
    w = torch.tensor(weights, dtype=torch.float64)
    w = w / w.sum()
    out = {}
    for k in keys:
        first = states[0][k]
        if first.is_floating_point():
            acc = torch.zeros_like(first, dtype=torch.float64)
            for wi, s in zip(w, states):
                acc += wi * s[k].to(torch.float64)
            out[k] = acc.to(first.dtype)
        else:
            out[k] = first.clone()
    return out
