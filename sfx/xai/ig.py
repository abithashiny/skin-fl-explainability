"""MODULE 10: Integrated Gradients (own implementation; the second attribution method that rules out method-specific effects)."""
from __future__ import annotations

from typing import Optional

import torch

from sfx.data.dataset import IMAGENET_MEAN, IMAGENET_STD
from sfx.xai.gradcam import _target_scores, normalize_maps


def integrated_gradients(model, x: torch.Tensor, site_idx: Optional[torch.Tensor] = None, target: str = "malignant",
                         steps: int = 16, chunk: int = 4) -> torch.Tensor:
    """(B,3,S,S) -> (B,S,S) heatmaps in [0,1]. Baseline = a black image. Heatmap = |attribution| summed over colour channels,
    clipped at the 99th percentile per image, then rescaled."""
    was_training = model.training
    model.eval()
    base = ((torch.zeros(1, 3, 1, 1) - IMAGENET_MEAN.view(1, 3, 1, 1)) / IMAGENET_STD.view(1, 3, 1, 1)).to(x.device).expand_as(x)
    delta = (x - base).detach()
    total = torch.zeros_like(x)
    alphas = [(k + 0.5) / steps for k in range(steps)]        # midpoint rule
    if target == "pred":
        with torch.no_grad():
            fixed = model(x, site_idx).argmax(1)
    try:
        for i in range(0, steps, chunk):
            for a in alphas[i:i + chunk]:
                with torch.enable_grad():
                    xi = (base + a * delta).detach().clone().requires_grad_(True)
                    logits = model(xi, site_idx)
                    if target == "pred":
                        score = logits.gather(1, fixed[:, None]).sum()
                    else:
                        score = _target_scores(logits, "malignant")
                    g = torch.autograd.grad(score, xi)[0]
                total += g.detach()
    finally:
        model.train(was_training)
    attr = delta * total / steps
    return normalize_maps(attr.abs().sum(1), clip_percentile=99.0)
