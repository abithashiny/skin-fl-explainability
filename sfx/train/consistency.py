"""SELECTIVE EXPLANATION CONSISTENCY (artifact invariance).

For an image x and a nuisance variant x2 of the SAME image (artifact removed, or moved to another edge), the SAME model should give
 * the same prediction                      L_pred = KL( p(x2) || p(x) )        (x2 is the reference: stop-gradient)
 * the same explanation (Grad-CAM, malignant score)   L_cam  = 0.5 * || m(x) - m(x2) ||_1   with m = rectified CAM, upsampled to
   image size and normalised to sum 1 (so only WHERE the evidence is counts, not how strong)
Total = CE + lambda_pred * L_pred + lambda_cam * L_cam.

What it deliberately does NOT do: it never compares different sites/clients, never compares different images, and has no term that
pushes maps towards uniform or towards any fixed location. Both terms are zero for an image with no artifact (x == x2).
The cross-entropy still acts on the unchanged training images, so the diagnostic signal in the lesion stays useful.
A lesion-localisation term is intentionally NOT included (only ~3% of images have masks, all in one site)."""
from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8


def cam_to_map(cam: torch.Tensor, size: int) -> torch.Tensor:
    """(B,h,w) raw CAM -> (B,size,size) rectified map normalised to sum 1 (all-zero maps stay zero)."""
    m = F.interpolate(F.relu(cam)[:, None], size=(size, size), mode="bilinear", align_corners=False)[:, 0]
    return m / m.flatten(1).sum(1).clamp_min(EPS)[:, None, None]


def prediction_consistency(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Mean KL(p_b || p_a); b is the stop-gradient reference."""
    pb = F.softmax(logits_b.detach(), dim=1)
    return (pb * (torch.log(pb + EPS) - F.log_softmax(logits_a, dim=1))).sum(1).mean()


def explanation_consistency(cam_a: torch.Tensor, cam_b: torch.Tensor, size: int) -> torch.Tensor:
    """Mean total-variation distance (0..1) between the normalised maps of a and the (stop-gradient) reference b."""
    ma, mb = cam_to_map(cam_a, size), cam_to_map(cam_b.detach(), size)
    return 0.5 * (ma - mb).abs().flatten(1).sum(1).mean()


def region_mass_consistency(cam_a: torch.Tensor, cam_b: torch.Tensor, reg_a: torch.Tensor, reg_b: torch.Tensor, size: int) -> torch.Tensor:
    """LOCALISED explanation term. For each artifact location R (where the ruler is in x, where it is in x2) the attribution mass inside R,
    relative to R's area share, must not depend on whether the ruler is there:  |r_x(R) - r_x2(R)|  (x2 stop-gradient). Averaged over the
    locations that exist (a 'removed' variant has no second location). Unlike the total-variation term it puts NO constraint on the
    rest of the map, so it cannot push maps towards an image-independent shape. reg_* are (B,H,W) 0/1 masks."""
    ma, mb = cam_to_map(cam_a, size), cam_to_map(cam_b.detach(), size)
    tot, cnt = ma.sum() * 0.0, ma.new_zeros(len(ma))
    for reg in (reg_a, reg_b):
        reg = reg.float()
        area = reg.flatten(1).mean(1)
        valid = (area > 0).float()
        ra = (ma * reg).flatten(1).sum(1) / area.clamp_min(1e-6)
        rb = (mb * reg).flatten(1).sum(1) / area.clamp_min(1e-6)
        tot = tot + ((ra - rb).abs() * valid).sum()
        cnt = cnt + valid
    return tot / cnt.sum().clamp_min(1.0)


@contextmanager
def frozen_bn_statistics(model):
    """Inside this context BatchNorm layers still normalise with the current batch (train mode) but do NOT update their running mean/variance
    (momentum 0), so a reference pass cannot contaminate the statistics that are later averaged across clients."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    old = [m.momentum for m in bns]
    try:
        for m in bns:
            m.momentum = 0.0
        yield
    finally:
        for m, mo in zip(bns, old):
            m.momentum = mo


def consistency_terms(model, x_a, x_b, has_pair, site_idx, logits_a, cam_a, mode: str = "tv", reg_a=None, reg_b=None, bn_safe: bool = False):
    """Given the already computed forward pass of x_a, run the reference pass on x_b (no gradient, full batch so BatchNorm sees a normal
    batch) and return (L_pred, L_cam, n_pairs) over the images that really carry an artifact (has_pair).
    mode 'tv': total-variation distance of the whole normalised maps;  mode 'region': localised mass term (needs reg_a, reg_b)."""
    with torch.no_grad():
        if bn_safe:
            with frozen_bn_statistics(model):
                logits_b, cam_b = model.forward_cam(x_b, site_idx)
        else:
            logits_b, cam_b = model.forward_cam(x_b, site_idx)
    n = int(has_pair.sum())
    if n == 0:
        z = logits_a.sum() * 0.0
        return z, z, 0
    size = x_a.shape[-1]
    if mode == "region":
        l_cam = region_mass_consistency(cam_a[has_pair], cam_b[has_pair], reg_a[has_pair], reg_b[has_pair], size)
    elif mode == "tv":
        l_cam = explanation_consistency(cam_a[has_pair], cam_b[has_pair], size)
    else:
        raise ValueError("mode must be 'tv' or 'region'")
    return prediction_consistency(logits_a[has_pair], logits_b[has_pair]), l_cam, n
