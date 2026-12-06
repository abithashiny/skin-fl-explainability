"""MODULE 3: resize every image to SxSx3, move boxes and masks with it, cache as uint8 arrays.

cache/images.npy   (N, S, S, 3) uint8
cache/masks.npy    (M, S, S)    uint8 0/1   expert masks only (M = images that have one); row given by index.mask_row
cache/index.csv    one row per image (cache_row = position in images.npy)
cache/meta.json    settings used (a change triggers a rebuild)

resize_mode: center_crop (default; square crop of the middle, so no black bars that would act as a site fingerprint)
             pad (keep everything, black bars) | stretch (fill the square, distorts)"""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from sfx.data.masks import load_mask
from sfx.utils.config import cache_dir, results_dir
from sfx.utils.io import load_json, save_json
from sfx.utils.log import get_logger
from sfx.viz import save_image_grid

log = get_logger()


def compute_geometry(w: int, h: int, size: int, mode: str) -> Dict[str, float]:
    """crop (left, top, cw, ch) -> resize to (nw, nh) -> paste at (ox, oy).  x' = (x-left)*sx + ox."""
    if mode == "stretch":
        left, top, cw, ch, nw, nh, ox, oy = 0, 0, w, h, size, size, 0, 0
    elif mode == "pad":
        s = min(size / w, size / h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        left, top, cw, ch, ox, oy = 0, 0, w, h, (size - nw) // 2, (size - nh) // 2
    elif mode == "center_crop":
        side = min(w, h)
        left, top, cw, ch = (w - side) // 2, (h - side) // 2, side, side
        nw = nh = size
        ox = oy = 0
    else:
        raise ValueError(f"resize_mode must be center_crop, pad or stretch, got {mode!r}")
    return dict(left=left, top=top, cw=cw, ch=ch, nw=nw, nh=nh, ox=ox, oy=oy, sx=nw / cw, sy=nh / ch)


def transform_box(box, g: Dict[str, float]) -> Optional[Tuple[float, float, float, float]]:
    """Move a box into cache coordinates; clip to the image area; None if nothing is left."""
    x1, y1, x2, y2 = box
    out = [(x1 - g["left"]) * g["sx"] + g["ox"], (y1 - g["top"]) * g["sy"] + g["oy"],
           (x2 - g["left"]) * g["sx"] + g["ox"], (y2 - g["top"]) * g["sy"] + g["oy"]]
    out[0], out[2] = [min(max(v, g["ox"]), g["ox"] + g["nw"]) for v in (out[0], out[2])]
    out[1], out[3] = [min(max(v, g["oy"]), g["oy"] + g["nh"]) for v in (out[1], out[3])]
    if out[2] - out[0] < 1 or out[3] - out[1] < 1:
        return None
    return tuple(float(v) for v in out)


def place(img: Image.Image, g: Dict[str, float], size: int, resample, mode: str = "RGB") -> np.ndarray:
    region = img.crop((g["left"], g["top"], g["left"] + g["cw"], g["top"] + g["ch"])).resize((int(g["nw"]), int(g["nh"])), resample)
    canvas = Image.new(mode, (size, size), 0)
    canvas.paste(region, (int(g["ox"]), int(g["oy"])))
    return np.array(canvas, dtype=np.uint8)


def _process(args):
    i, row, size, mode = args
    w, h = int(row["width"]), int(row["height"])
    g = compute_geometry(w, h, size, mode)
    with Image.open(row["image_path"]) as im:
        arr = place(im.convert("RGB"), g, size, Image.BILINEAR, "RGB")
    box, mask = None, None
    if row["mask_source"] == "expert" and isinstance(row["mask_path"], str):
        m = load_mask(row["mask_path"], w, h)
        mask = (place(Image.fromarray(m * 255), g, size, Image.NEAREST, "L") > 127).astype(np.uint8)
        box = transform_box((row["box_x1"], row["box_y1"], row["box_x2"], row["box_y2"]), g)
    return i, arr, mask, box, hashlib.md5(arr.tobytes()).hexdigest()


def build_cache(df: pd.DataFrame, pp: dict, croot: Path, force: bool) -> pd.DataFrame:
    size, mode = int(pp["image_size"]), pp.get("resize_mode", "center_crop")
    settings = {"image_size": size, "resize_mode": mode, "n_images": len(df)}
    if not force and (croot / "meta.json").exists() and (croot / "index.csv").exists():
        old = load_json(croot / "meta.json")
        if all(old.get(k) == v for k, v in settings.items()):
            log.info("cache is up to date, skipping (use --force to rebuild)")
            return pd.read_csv(croot / "index.csv")
    df = df.sort_values("image_id").reset_index(drop=True)
    n = len(df)
    images = np.lib.format.open_memmap(croot / "images.npy", mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    masks_list, mask_row = [], np.full(n, -1, dtype=int)
    boxes = np.full((n, 4), np.nan, dtype=np.float32)
    md5 = [""] * n
    jobs = [(i, r.to_dict(), size, mode) for i, r in df.iterrows()]
    with ThreadPoolExecutor(max_workers=int(pp.get("workers", 4))) as ex:
        for i, arr, mask, box, h in tqdm(ex.map(_process, jobs), total=n, desc="cache images", leave=False):
            images[i] = arr
            md5[i] = h
            if mask is not None:
                mask_row[i] = len(masks_list)
                masks_list.append(mask)
            if box is not None:
                boxes[i] = box
    images.flush()
    if masks_list:
        np.save(croot / "masks.npy", np.stack(masks_list))
    elif (croot / "masks.npy").exists():
        (croot / "masks.npy").unlink()

    idx = df[["image_id", "provenance", "label", "class8", "group_id", "group_reliable", "age_approx", "anatom_site_general", "sex", "width", "height", "mask_source"]].copy()
    idx.insert(0, "cache_row", np.arange(n))
    idx["uid"] = idx["image_id"]
    idx["has_mask"] = mask_row >= 0
    idx["mask_row"] = mask_row
    idx[["box_x1", "box_y1", "box_x2", "box_y2"]] = boxes
    idx["has_box"] = ~np.isnan(boxes[:, 0])
    idx["box_area_frac"] = np.where(idx["has_box"], (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) / float(size * size), np.nan)
    idx["md5"] = md5
    idx["is_duplicate"] = idx.duplicated("md5", keep="first")
    idx.to_csv(croot / "index.csv", index=False)
    save_json({**settings, "n_masks": len(masks_list), "n_duplicates": int(idx["is_duplicate"].sum())}, croot / "meta.json")
    return idx


def load_cache(croot: Path):
    images = np.load(croot / "images.npy", mmap_mode="r")
    masks = np.load(croot / "masks.npy", mmap_mode="r") if (croot / "masks.npy").exists() else None
    return images, masks, pd.read_csv(croot / "index.csv")


def run_module3(cfg, force: bool = False) -> pd.DataFrame:
    m2, out, croot = results_dir(cfg, 2), results_dir(cfg, 3), cache_dir(cfg)
    df = pd.read_csv(m2 / "records_masks.csv", dtype={"mask_path": "string"})
    df["mask_path"] = df["mask_path"].astype(object).where(df["mask_path"].notna(), None)
    pp = cfg["preprocess"]
    idx = build_cache(df, pp, croot, force)
    dups = idx[idx["is_duplicate"] | idx.duplicated("md5", keep=False)].sort_values("md5")
    dups[["md5", "uid", "provenance", "is_duplicate"]].to_csv(out / "duplicates.csv", index=False)
    cross = dups.groupby("md5").filter(lambda g: g["provenance"].nunique() > 1)
    rep = {"n_images": len(idx), "n_exact_duplicates": int(idx["is_duplicate"].sum()),
           "n_duplicate_groups_across_sites": int(cross["md5"].nunique()), "n_with_expert_mask": int(idx["has_mask"].sum()),
           "image_size": pp["image_size"], "resize_mode": pp.get("resize_mode", "center_crop")}
    save_json(rep, out / "preprocess_report.json")
    if rep["n_duplicate_groups_across_sites"]:
        log.warning(f"{rep['n_duplicate_groups_across_sites']} exact-duplicate images appear in more than one site. Later duplicates are dropped in Module 4.")
    images, masks, index = load_cache(croot)
    samp = index.sample(n=min(pp.get("preview_n", 12), len(index)), random_state=cfg["project"]["seed"])
    items = []
    for _, r in samp.iterrows():
        k = int(r["cache_row"])
        mk = np.array(masks[int(r["mask_row"])]) if r["has_mask"] else None
        items.append((np.array(images[k]), (r["box_x1"], r["box_y1"], r["box_x2"], r["box_y2"]) if r["has_box"] else None, mk, f"{r['provenance']} {r['uid']} y={int(r['label'])}"))
    save_image_grid(items, out / "overlay_cached.png", title=f"cached {pp['image_size']}x{pp['image_size']} ({rep['resize_mode']}); boxes/masks moved with the image")
    log.info(f"Module 3 done -> {croot}, report in {out}")
    return idx
