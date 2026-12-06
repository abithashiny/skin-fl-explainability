"""PyTorch Dataset over the cached sites. Used by every training and explanation module. Requires torch."""
from __future__ import annotations

import random
from typing import Callable, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from sfx.data.preprocess import load_cache
from sfx.utils.config import cache_dir, results_dir

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def site_names(cfg) -> List[str]:
    return sorted(pd.read_csv(results_dir(cfg, 4) / "site_membership.csv")["site"].unique())


class SiteDataset(Dataset):
    """One site, one split, one split-seed.

    transform: None, or an object like PlantedArtifact (has .render(arr, meta) -> (arr, artifact_mask)), or a function (arr, meta) -> arr.
    augment:   random horizontal/vertical flips (applied consistently to image, masks and box).
    uids:      optional list of uids to keep (used for the fixed probe set).
    Item keys: image [3,S,S] normalized, label, site_idx, uid, box [4] (NaN if none), has_box, box_mask [1,S,S], mask [1,S,S],
               has_mask, artifact_mask [1,S,S], site."""

    def __init__(self, cfg, site: str, split: str, seed: int = 0, transform=None, augment: bool = False, uids: Optional[Sequence[str]] = None):
        members = pd.read_csv(results_dir(cfg, 4) / "site_membership.csv")
        splits = pd.read_csv(results_dir(cfg, 4) / "splits.csv")
        self.sites = sorted(members["site"].unique())
        splits = splits[splits["seed"] == seed]
        df = members[members["site"] == site].merge(splits[["uid", "split"]], on="uid")
        df = df[df["split"] == split]
        if uids is not None:
            df = df[df["uid"].isin(set(uids))]
        self.df = df.reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"No images for site={site}, split={split}, seed={seed}")
        self.site, self.transform, self.augment = site, transform, augment
        self.site_idx = self.sites.index(site)
        self.images, self.masks, index = load_cache(cache_dir(cfg))
        self.index = index.set_index("cache_row")
        self.size = int(self.images.shape[1])

    def __len__(self) -> int:
        return len(self.df)

    @property
    def labels(self) -> np.ndarray:
        return self.df["label"].to_numpy()

    def __getitem__(self, i: int) -> dict:
        r = self.df.iloc[i]
        k = int(r["cache_row"])
        meta = self.index.loc[k]
        S = self.size
        arr = np.array(self.images[k])
        mask = np.array(self.masks[int(meta["mask_row"])]) if bool(meta["has_mask"]) and self.masks is not None else np.zeros((S, S), np.uint8)
        has_box = bool(meta["has_box"])
        box = np.array([meta["box_x1"], meta["box_y1"], meta["box_x2"], meta["box_y2"]], dtype=np.float32) if has_box else np.full(4, np.nan, np.float32)
        art = np.zeros((S, S), dtype=bool)
        if self.transform is not None:
            tm = {"uid": r["orig_uid"], "label": int(r["label"]), "site": self.site}
            if hasattr(self.transform, "render"):
                arr, art = self.transform.render(arr, tm)
            else:
                arr = self.transform(arr, tm)
        if self.augment:
            if random.random() < 0.5:
                arr, mask, art = arr[:, ::-1], mask[:, ::-1], art[:, ::-1]
                if has_box:
                    box = np.array([S - box[2], box[1], S - box[0], box[3]], dtype=np.float32)
            if random.random() < 0.5:
                arr, mask, art = arr[::-1], mask[::-1], art[::-1]
                if has_box:
                    box = np.array([box[0], S - box[3], box[2], S - box[1]], dtype=np.float32)
        arr, mask, art = np.ascontiguousarray(arr), np.ascontiguousarray(mask), np.ascontiguousarray(art)
        x = torch.from_numpy(arr).permute(2, 0, 1).float().div(255.0)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        box_mask = torch.zeros(1, S, S)
        if has_box:
            x1, y1, x2, y2 = int(np.floor(box[0])), int(np.floor(box[1])), int(np.ceil(box[2])), int(np.ceil(box[3]))
            box_mask[:, y1:y2, x1:x2] = 1.0
        return {"image": x, "label": int(r["label"]), "site_idx": self.site_idx, "uid": r["uid"], "site": self.site,
                "box": torch.from_numpy(box), "has_box": has_box, "box_mask": box_mask,
                "mask": torch.from_numpy(mask).float().unsqueeze(0), "has_mask": bool(meta["has_mask"]),
                "artifact_mask": torch.from_numpy(art.astype(np.float32)).unsqueeze(0)}


def make_loader(ds: Dataset, batch_size: int = 32, shuffle: bool = False, num_workers: int = 0, drop_last: bool = False) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, drop_last=drop_last)
