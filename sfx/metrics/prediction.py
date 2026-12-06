"""Prediction metrics: AUC, accuracy, balanced accuracy, precision, sensitivity, specificity, F1, confusion matrix, ECE,
plus a bootstrap confidence interval helper.  The decision threshold is a fixed argument (default 0.5); if you tune it,
tune it on VALIDATION data only."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def expected_calibration_error(labels: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """ECE for the malignant-class probability, binned by confidence of the predicted class."""
    pred = (probs >= 0.5).astype(int)
    conf = np.where(pred == 1, probs, 1 - probs)
    correct = (pred == labels).astype(float)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def compute_metrics(labels, probs, threshold: float = 0.5) -> dict:
    labels, probs = np.asarray(labels).astype(int), np.asarray(probs, dtype=float)
    pred = (probs >= threshold).astype(int)
    tp, tn = int(((pred == 1) & (labels == 1)).sum()), int(((pred == 0) & (labels == 0)).sum())
    fp, fn = int(((pred == 1) & (labels == 0)).sum()), int(((pred == 0) & (labels == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    return {"n": int(len(labels)), "auc": float(roc_auc_score(labels, probs)) if len(set(labels)) == 2 else float("nan"),
            "f1": float(f1_score(labels, pred, zero_division=0)), "precision": prec, "sensitivity": sens, "specificity": spec,
            "accuracy": float((pred == labels).mean()), "balanced_accuracy": float(np.nanmean([sens, spec])),
            "ece": expected_calibration_error(labels, probs), "malignant_fraction": float(labels.mean()),
            "threshold": float(threshold), "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def bootstrap_ci(labels, probs, metric: str = "auc", n_boot: int = 1000, alpha: float = 0.05, seed: int = 0,
                 threshold: float = 0.5) -> Dict[str, float]:
    """Percentile bootstrap over test images. NOTE: images of one lesion are correlated, so for sites with several images
    per lesion (S1, S2) this interval is somewhat too narrow; report it as approximate."""
    labels, probs = np.asarray(labels).astype(int), np.asarray(probs, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(labels), len(labels))
        if metric == "auc" and len(set(labels[i])) < 2:
            continue
        vals.append(compute_metrics(labels[i], probs[i], threshold)[metric])
    vals = np.array(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_boot": 0}
    return {"mean": float(vals.mean()), "lo": float(np.quantile(vals, alpha / 2)), "hi": float(np.quantile(vals, 1 - alpha / 2)), "n_boot": int(len(vals))}


def mean_site_score(metrics_by_site: Dict[str, dict]) -> float:
    """Checkpoint-selection score used by EVERY method: mean over sites of validation ROC-AUC
    (balanced accuracy for a site whose validation split has a single class)."""
    vals = [m["auc"] if not np.isnan(m["auc"]) else m["balanced_accuracy"] for m in metrics_by_site.values()]
    return float(np.mean(vals))
