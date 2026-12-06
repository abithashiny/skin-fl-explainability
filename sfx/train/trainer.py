"""MODULE 6: training loop, prediction and evaluation helpers (shared by local, central and federated runs)."""
from __future__ import annotations

import copy
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from sfx.metrics.prediction import compute_metrics, mean_site_score
from sfx.train.consistency import consistency_terms


def get_device(cfg=None) -> torch.device:
    want = (cfg or {}).get("train", {}).get("device", "auto")
    if want == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if want == "auto" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def class_weights(labels, device) -> torch.Tensor:
    """Inverse-frequency weights so the rarer class counts more (plan: weighted loss for imbalance)."""
    labels = np.asarray(labels).astype(int)
    counts = np.bincount(labels, minlength=2).astype(float)
    counts[counts == 0] = 1.0
    w = counts.sum() / (2.0 * counts)
    return torch.tensor(w, dtype=torch.float32, device=device)


def train_one_epoch(model, loader, optimizer, device, weights: Optional[torch.Tensor] = None,
                    prox_ref: Optional[Dict[str, torch.Tensor]] = None, prox_mu: float = 0.0, max_batches: Optional[int] = None,
                    stats: Optional[dict] = None, consistency: Optional[dict] = None) -> float:
    """One pass over `loader`. prox_ref/prox_mu add the Ditto proximal term  mu/2 * ||w - w_ref||^2.
    stats (optional dict) accumulates the training budget: 'samples' and 'steps' actually processed.
    consistency (optional dict {lambda_pred, lambda_cam}): selective explanation consistency; needs batches from PairedArtifactDataset
    (key image_b). Adds lambda_pred*L_pred + lambda_cam*L_cam on the images that carry an artifact; sums are logged into `stats`."""
    model.train()
    crit = nn.CrossEntropyLoss(weight=weights)
    total, n = 0.0, 0
    for b, batch in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        x, y = batch["image"].to(device), batch["label"].to(device)
        if x.shape[0] < 2:       # BatchNorm cannot train on a single image
            continue
        optimizer.zero_grad()
        sidx = batch["site_idx"].to(device)
        if consistency is not None and "image_b" in batch:
            logits, cam_a = model.forward_cam(x, sidx)
            loss = crit(logits, y)
            l_pred, l_cam, n_pairs = consistency_terms(model, x, batch["image_b"].to(device), batch["has_pair"].to(device), sidx, logits, cam_a,
                                                       mode=consistency.get("cam_mode", "tv"), reg_a=batch["artifact_mask"][:, 0].to(device), reg_b=batch["artifact_mask_b"][:, 0].to(device),
                                                       bn_safe=bool(consistency.get("bn_safe", False)))
            loss = loss + float(consistency["lambda_pred"]) * l_pred + float(consistency["lambda_cam"]) * l_cam
            if stats is not None:
                stats["sc_pairs"] = stats.get("sc_pairs", 0) + n_pairs
                stats["sc_pred_sum"] = stats.get("sc_pred_sum", 0.0) + float(l_pred.detach()) * n_pairs
                stats["sc_cam_sum"] = stats.get("sc_cam_sum", 0.0) + float(l_cam.detach()) * n_pairs
        else:
            loss = crit(model(x, sidx), y)
        if prox_ref is not None and prox_mu > 0:
            reg = 0.0
            for name, p in model.named_parameters():
                if name in prox_ref:
                    reg = reg + ((p - prox_ref[name].to(p.device)) ** 2).sum()
            loss = loss + 0.5 * prox_mu * reg
        loss.backward()
        optimizer.step()
        total += float(loss.item()) * x.shape[0]
        n += x.shape[0]
        if stats is not None:
            stats["samples"] = stats.get("samples", 0) + int(x.shape[0])
            stats["steps"] = stats.get("steps", 0) + 1
    return total / max(n, 1)


@torch.no_grad()
def predict(model, loader, device) -> Dict[str, np.ndarray]:
    model.eval()
    probs, labels, uids, sites = [], [], [], []
    for batch in loader:
        logits = model(batch["image"].to(device), batch["site_idx"].to(device))
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        labels.append(batch["label"].numpy())
        uids += list(batch["uid"])
        sites += list(batch["site"])
    return {"probs": np.concatenate(probs), "labels": np.concatenate(labels), "uids": np.array(uids), "sites": np.array(sites)}


def evaluate(model, loader, device) -> dict:
    p = predict(model, loader, device)
    return compute_metrics(p["labels"], p["probs"])


def _validate(model, val, device):
    """val is one DataLoader, or a dict {site: DataLoader}. Returns (score, per-site metrics)."""
    if isinstance(val, dict):
        per = {k: evaluate(model, v, device) for k, v in val.items()}
    else:
        per = {"val": evaluate(model, val, device)}
    return mean_site_score(per), per


def fit(model, train_loader, val_loader, device, epochs: int, lr: float, weight_decay: float = 1e-4,
        patience: int = 5, weights: Optional[torch.Tensor] = None, max_batches: Optional[int] = None, verbose: bool = True,
        stats: Optional[dict] = None):
    """Train with AdamW; keep the epoch with the best validation score (early stopping).
    SELECTION CRITERION (same for every method): mean over sites of validation ROC-AUC. Pass val_loader as a dict
    {site: loader} for pooled training; a single loader means a single site. The test set is never used here.
    Returns (history DataFrame, best_state_dict)."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    hist, best_score, best_state, bad = [], -1.0, copy.deepcopy(model.state_dict()), 0
    for ep in range(1, epochs + 1):
        loss = train_one_epoch(model, train_loader, opt, device, weights, max_batches=max_batches, stats=stats)
        score, per = _validate(model, val_loader, device)
        row = {"epoch": ep, "train_loss": loss, "val_score_mean_auc": score,
               "val_auc": float(np.nanmean([m["auc"] for m in per.values()])) if any(not np.isnan(m["auc"]) for m in per.values()) else float("nan"),
               "val_balanced_acc": float(np.mean([m["balanced_accuracy"] for m in per.values()]))}
        for k, m in per.items():
            row[f"val_auc_{k}"] = m["auc"]
        row["is_best"] = score > best_score
        hist.append(row)
        if verbose:
            tqdm.write(f"  epoch {ep:02d}  loss {loss:.4f}  mean val AUC {score:.4f}  val bal.acc {row['val_balanced_acc']:.4f}")
        if score > best_score:
            best_score, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return pd.DataFrame(hist), best_state
