"""MODULE 10: Grad-CAM (own implementation, no external package)."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def normalize_maps(h: torch.Tensor, clip_percentile: Optional[float] = None) -> torch.Tensor:
    """Per-image rescale of (B,H,W) maps to [0,1]. Constant maps become zeros."""
    b = h.shape[0]
    flat = h.reshape(b, -1)
    if clip_percentile is not None:
        hi = torch.quantile(flat, clip_percentile / 100.0, dim=1, keepdim=True)
        flat = torch.minimum(flat, hi)
    lo, hi = flat.min(1, keepdim=True).values, flat.max(1, keepdim=True).values
    out = (flat - lo) / (hi - lo).clamp_min(1e-12)
    out = torch.where((hi - lo) > 1e-12, out, torch.zeros_like(out))
    return out.reshape_as(h)


def _target_scores(logits: torch.Tensor, target: str) -> torch.Tensor:
    if target == "malignant":
        cls = torch.ones(logits.shape[0], dtype=torch.long, device=logits.device)
    elif target == "benign":
        cls = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
    else:
        cls = logits.argmax(1)
    return logits.gather(1, cls[:, None]).sum()


def grad_cam(model, x: torch.Tensor, site_idx: Optional[torch.Tensor] = None, target: str = "malignant", relu: bool = True) -> torch.Tensor:
    """(B,3,S,S) -> (B,S,S) heatmaps in [0,1]. target: 'malignant' (class 1 score), 'benign' (class 0 score) or 'pred' (predicted class).
    relu=False keeps negative evidence too (used only by the randomization sanity check, where a ReLU can zero out a random network)."""
    was_training = model.training
    model.eval()
    store = {}
    handle = model.target_layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    try:
        with torch.enable_grad():
            x = x.detach().clone().requires_grad_(True)
            logits = model(x, site_idx)
            acts = store["a"]
            grads = torch.autograd.grad(_target_scores(logits, target), acts)[0]
    finally:
        handle.remove()
        model.train(was_training)
    w = grads.mean(dim=(2, 3), keepdim=True)
    cam = (w * acts).sum(dim=1, keepdim=True)
    cam = F.relu(cam) if relu else cam
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    return normalize_maps(cam.detach())
