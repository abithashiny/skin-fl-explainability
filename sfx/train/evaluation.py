"""Evaluate a model on the test split of every site, and measure how much it relies on the planted artifact."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from sfx.data.artifacts import PlantedArtifact, build_artifact
from sfx.data.dataset import SiteDataset, make_loader, site_names
from sfx.train.trainer import evaluate


def artifact_transform(cfg, mode: str = "planted") -> Optional[PlantedArtifact]:
    return build_artifact(cfg, mode) if cfg.get("artifact") else None


def evaluate_all_sites(model, cfg, seed: int, device, split: str = "test") -> Dict[str, dict]:
    bs = int(cfg.get("train", {}).get("batch_size", 32))
    tf = artifact_transform(cfg)
    out = {}
    for site in site_names(cfg):
        try:
            ds = SiteDataset(cfg, site, split, seed, transform=tf)
        except ValueError:
            continue
        out[site] = evaluate(model, make_loader(ds, bs), device)
    return out


def artifact_reliance(model, cfg, seed: int, device, split: str = "test") -> Optional[dict]:
    """Accuracy/AUC on the artifact site with the artifact as planted, removed ('none') and inverted ('flipped').
    A model that uses the artifact drops when it is removed and drops a lot more when it is flipped."""
    if not cfg.get("artifact"):
        return None
    site = cfg["artifact"].get("site", "S6")
    if site not in site_names(cfg):
        return None
    bs = int(cfg.get("train", {}).get("batch_size", 32))
    res = {}
    for mode in ("planted", "none", "flipped"):
        ds = SiteDataset(cfg, site, split, seed, transform=artifact_transform(cfg, mode))
        res[mode] = evaluate(model, make_loader(ds, bs), device)
    res["auc_drop_when_removed"] = res["planted"]["auc"] - res["none"]["auc"]
    res["auc_drop_when_flipped"] = res["planted"]["auc"] - res["flipped"]["auc"]
    return res
