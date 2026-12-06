"""MODULE 2: attach expert lesion masks (ISIC 2018 Task 1 style) by image id and derive a bounding box from each.

Mask files are matched on the image id: ISIC_0000123_segmentation.png -> ISIC_0000123.
Images without an expert mask keep box = NaN here. Model-derived masks for those images are produced later
in a later module and are always flagged as derived, never as expert."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from sfx.utils.config import results_dir
from sfx.utils.io import save_json
from sfx.utils.log import get_logger
from sfx.viz import save_image_grid

log = get_logger()
MASK_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def index_masks(masks_dir: Path) -> Dict[str, Path]:
    out = {}
    for p in sorted(masks_dir.rglob("*")):
        if p.suffix.lower() in MASK_EXTS:
            stem = p.stem
            for suf in ("_segmentation", "_mask", "_lesion"):
                if stem.endswith(suf):
                    stem = stem[: -len(suf)]
            out[stem] = p
    return out


def mask_to_box(mask: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def load_mask(path: str, width: int, height: int) -> np.ndarray:
    m = Image.open(path).convert("L")
    if m.size != (width, height):
        m = m.resize((width, height), Image.NEAREST)
    return (np.array(m) > 127).astype(np.uint8)


def attach_masks(df: pd.DataFrame, masks_dir: Optional[str]) -> Tuple[pd.DataFrame, dict]:
    df = df.copy()
    df["mask_source"] = "none"
    for c in ("box_x1", "box_y1", "box_x2", "box_y2", "box_area_frac"):
        df[c] = np.nan
    stats = {"masks_dir_files": 0, "matched": 0, "empty_mask": 0}
    if not masks_dir or not Path(masks_dir).expanduser().is_dir():
        if masks_dir:
            log.warning(f"masks_dir not found: {masks_dir}. Continuing without expert masks.")
        return df, stats
    idx = index_masks(Path(masks_dir).expanduser())
    stats["masks_dir_files"] = len(idx)
    for i, r in tqdm(df.iterrows(), total=len(df), desc="match masks", leave=False):
        p = idx.get(r["image_id"])
        if p is None:
            continue
        m = load_mask(str(p), int(r["width"]), int(r["height"]))
        box = mask_to_box(m)
        if box is None:
            stats["empty_mask"] += 1
            continue
        df.loc[i, "mask_path"] = str(p)
        df.loc[i, "mask_source"] = "expert"
        df.loc[i, ["box_x1", "box_y1", "box_x2", "box_y2"]] = box
        df.loc[i, "box_area_frac"] = (box[2] - box[0]) * (box[3] - box[1]) / (r["width"] * r["height"])
        stats["matched"] += 1
    return df, stats


def run_module2(cfg, force: bool = False) -> pd.DataFrame:
    m1, out = results_dir(cfg, 1), results_dir(cfg, 2)
    df = pd.read_csv(m1 / "records.csv", dtype={"mask_path": "string"})
    df["mask_path"] = df["mask_path"].astype(object).where(df["mask_path"].notna(), None)
    df, stats = attach_masks(df, cfg["data"]["isic2019"].get("masks_dir"))
    df["has_expert_mask"] = df["mask_source"] == "expert"
    df.to_csv(out / "records_masks.csv", index=False)

    cov = df.groupby("provenance").agg(n_images=("image_id", "size"), n_expert_masks=("has_expert_mask", "sum"),
                                       median_box_area_frac=("box_area_frac", "median")).reset_index()
    cov["mask_coverage"] = (cov["n_expert_masks"] / cov["n_images"]).round(4)
    cov.to_csv(out / "mask_coverage.csv", index=False)
    save_json(stats, out / "mask_match_stats.json")
    log.info("\n" + cov.to_string(index=False))
    if stats["masks_dir_files"] and stats["matched"] == 0:
        log.warning("Mask files were found but none matched an image id. Check that mask names look like ISIC_0000123_segmentation.png")
    for prov, g in df[df["has_expert_mask"]].groupby("provenance"):
        samp = g.sample(n=min(cfg.get("masks", {}).get("preview_n", 8), len(g)), random_state=cfg["project"]["seed"])
        items = []
        for _, r in samp.iterrows():
            img = np.array(Image.open(r["image_path"]).convert("RGB"))
            items.append((img, (r["box_x1"], r["box_y1"], r["box_x2"], r["box_y2"]), load_mask(r["mask_path"], int(r["width"]), int(r["height"])), f"{r['image_id']} y={int(r['label'])}"))
        save_image_grid(items, out / f"overlay_{prov}.png", title=f"{prov}: yellow = expert mask, red = derived box")
    log.info(f"Module 2 done -> {out}  (expert masks cover {df['has_expert_mask'].mean():.1%} of images; the other images have no mask yet; model-derived masks are added in a later module)")
    return df
