"""Paired (original, nuisance-variant) training data for selective explanation consistency.

Item = the training image as the client normally sees it (artifact present or not, according to the planted association)
       + image_b: the SAME underlying image with the artifact REMOVED (clean) or MOVED to the perpendicular edge (random choice).
Both are rendered on the fly from the one cached image, so the pair always belongs to the same split (no leakage), the label is
identical, and the clean variant is exactly the cached original. The same random flips are applied to both."""
from __future__ import annotations

import random

import numpy as np
from torch.utils.data import Dataset

from sfx.data.artifacts import build_artifact, build_moved_artifact
from sfx.data.dataset import SiteDataset


class PairedArtifactDataset(Dataset):
    def __init__(self, cfg, site: str, split: str, seed: int = 0, augment: bool = True, move_prob: float = 0.5):
        self.a = SiteDataset(cfg, site, split, seed, build_artifact(cfg, "planted"))
        self.clean = SiteDataset(cfg, site, split, seed, build_artifact(cfg, "none"))
        self.moved = SiteDataset(cfg, site, split, seed, build_moved_artifact(cfg))
        ids = self.a.df["uid"].to_numpy()
        assert (ids == self.clean.df["uid"].to_numpy()).all() and (ids == self.moved.df["uid"].to_numpy()).all()
        self.df, self.site, self.split, self.augment, self.move_prob = self.a.df, site, split, augment, move_prob

    def __len__(self) -> int:
        return len(self.a)

    @property
    def labels(self) -> np.ndarray:
        return self.a.labels

    def __getitem__(self, i: int) -> dict:
        ia = self.a[i]
        use_moved = random.random() < self.move_prob
        ib = (self.moved if use_moved else self.clean)[i]
        out = {"image": ia["image"], "image_b": ib["image"], "label": ia["label"], "site_idx": ia["site_idx"], "uid": ia["uid"], "site": ia["site"],
               "has_pair": bool(ia["artifact_mask"].any()), "artifact_mask": ia["artifact_mask"], "artifact_mask_b": ib["artifact_mask"], "variant_is_moved": use_moved}
        if self.augment:
            if random.random() < 0.5:
                out["image"], out["image_b"], out["artifact_mask"], out["artifact_mask_b"] = (out["image"].flip(-1), out["image_b"].flip(-1), out["artifact_mask"].flip(-1), out["artifact_mask_b"].flip(-1))
            if random.random() < 0.5:
                out["image"], out["image_b"], out["artifact_mask"], out["artifact_mask_b"] = (out["image"].flip(-2), out["image_b"].flip(-2), out["artifact_mask"].flip(-2), out["artifact_mask_b"].flip(-2))
        return out
