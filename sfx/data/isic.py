"""MODULE 1: read ISIC 2019 (training images + ground truth + metadata), assign each image to its source
institution ("site"), build a binary benign/malignant label, and write an audit table.

Expected files (official ISIC 2019 download):
  images folder           ISIC_2019_Training_Input/*.jpg           (found recursively)
  ground truth CSV        ISIC_2019_Training_GroundTruth.csv       columns: image, MEL, NV, BCC, AK, BKL, DF, VASC, SCC, UNK
  metadata CSV            ISIC_2019_Training_Metadata.csv          columns: image, age_approx, anatom_site_general, lesion_id, sex

SOURCE ("provenance") of an image, in order of priority:
  1. optional override CSV (image,provenance)
  2. lesion_id prefix: HAM_ -> HAM (Medical University of Vienna), BCN_ -> BCN (Hospital Clinic Barcelona)
  3. image size: 600x450 -> HAM, 1024x1024 -> BCN
  4. everything else -> MSK (anonymous source)
The audit writes a prefix-vs-size cross-table so you can check that rules 2 and 3 agree on YOUR download."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from sfx.utils.config import results_dir
from sfx.utils.io import save_json
from sfx.utils.log import get_logger

log = get_logger()

CLASS_COLUMNS = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
IMG_EXTS = {".jpg", ".jpeg", ".png"}
RECORD_COLUMNS = ["image_id", "image_path", "width", "height", "class8", "label", "group_id", "group_reliable",
                  "provenance", "provenance_rule", "prov_by_prefix", "prov_by_size",
                  "age_approx", "anatom_site_general", "sex", "mask_path"]


class DataError(RuntimeError):
    pass


def index_images(images_dir: Path) -> Dict[str, Path]:
    if not images_dir.is_dir():
        raise DataError(f"images_dir not found: {images_dir}. Set data.isic2019.images_dir in the config.")
    idx = {p.stem: p for p in sorted(images_dir.rglob("*")) if p.suffix.lower() in IMG_EXTS}
    if not idx:
        raise DataError(f"No image files under {images_dir}.")
    return idx


def load_ground_truth(csv_path: Path) -> pd.DataFrame:
    if not Path(csv_path).is_file():
        raise DataError(f"ground_truth_csv not found: {csv_path}")
    gt = pd.read_csv(csv_path)
    missing = [c for c in ["image"] + CLASS_COLUMNS if c not in gt.columns]
    if missing:
        raise DataError(f"ground truth CSV is missing columns {missing}. Found: {list(gt.columns)}")
    onehot = gt[CLASS_COLUMNS].to_numpy(dtype=float)
    has = onehot.max(axis=1) > 0
    gt = gt.loc[has].copy()
    gt["class8"] = [CLASS_COLUMNS[i] for i in onehot[has].argmax(axis=1)]
    return gt[["image", "class8"]]


def binary_label(class8: pd.Series, malignant, benign, ak_policy: str) -> pd.Series:
    mal, ben = set(malignant), set(benign)
    ak_val = {"exclude": np.nan, "benign": 0.0, "malignant": 1.0}[ak_policy]

    def f(c):
        if c in mal:
            return 1.0
        if c in ben:
            return 0.0
        if c == "AK":
            return ak_val
        return np.nan

    return class8.map(f)


def prov_from_prefix(lesion_id) -> Optional[str]:
    if isinstance(lesion_id, str):
        if lesion_id.startswith("HAM_"):
            return "HAM"
        if lesion_id.startswith("BCN_"):
            return "BCN"
    return None


def prov_from_size(w: int, h: int, rules: dict, other: str) -> str:
    for name, wh in rules.items():
        if (w, h) == tuple(wh):
            return name
    return other


def build_records(dcfg: dict, seed: int = 0) -> pd.DataFrame:
    images = index_images(Path(dcfg["images_dir"]).expanduser())
    gt = load_ground_truth(Path(dcfg["ground_truth_csv"]).expanduser())
    n_gt = len(gt)
    gt = gt[gt["image"].isin(images)].copy()
    n_missing_images = n_gt - len(gt)

    meta = pd.DataFrame({"image": gt["image"]})
    if dcfg.get("metadata_csv"):
        m = pd.read_csv(Path(dcfg["metadata_csv"]).expanduser())
        meta = meta.merge(m, on="image", how="left")
    for c in ("lesion_id", "age_approx", "anatom_site_general", "sex"):
        if c not in meta.columns:
            meta[c] = np.nan
    df = gt.merge(meta, on="image", how="left")

    df["label"] = binary_label(df["class8"], dcfg["malignant_classes"], dcfg["benign_classes"], dcfg.get("ak_policy", "exclude"))
    n_before_label_filter = len(df)
    df = df[df["label"].notna()].copy()
    n_dropped_by_label_policy = n_before_label_filter - len(df)
    df["label"] = df["label"].astype(int)

    df["image_path"] = [str(images[i]) for i in df["image"]]
    sizes = [Image.open(p).size for p in tqdm(df["image_path"], desc="read image sizes", leave=False)]
    df["width"] = [s[0] for s in sizes]
    df["height"] = [s[1] for s in sizes]

    rules = dcfg.get("size_rules", {"HAM": [600, 450], "BCN": [1024, 1024]})
    other = dcfg.get("other_name", "MSK")
    df["prov_by_prefix"] = [prov_from_prefix(x) for x in df["lesion_id"]]
    df["prov_by_size"] = [prov_from_size(w, h, rules, other) for w, h in zip(df["width"], df["height"])]
    prov, rule = [], []
    override = {}
    if dcfg.get("provenance_csv"):
        o = pd.read_csv(Path(dcfg["provenance_csv"]).expanduser())
        override = dict(zip(o["image"], o["provenance"]))
    for img, p_pre, p_size in zip(df["image"], df["prov_by_prefix"], df["prov_by_size"]):
        if img in override:
            prov.append(override[img]); rule.append("override_csv")
        elif pd.notna(p_pre):
            prov.append(p_pre); rule.append("lesion_id_prefix")
        elif p_size != other:
            prov.append(p_size); rule.append("image_size")
        else:
            prov.append(other); rule.append("default_other")
    df["provenance"], df["provenance_rule"] = prov, rule

    df["group_reliable"] = df["lesion_id"].notna()
    df["group_id"] = np.where(df["group_reliable"], df["lesion_id"].astype(str), df["image"].astype(str))
    df = df.rename(columns={"image": "image_id"})
    df["mask_path"] = None

    cap = dcfg.get("max_images_per_site")
    if cap:   # quick-test mode: keep whole lesions, about `cap` images per site
        rng = np.random.default_rng(seed)
        keep = []
        for _, g in df.groupby("provenance"):
            groups = np.array(list(g["group_id"].unique()), dtype=object)
            rng.shuffle(groups)
            n = 0
            for gid in groups:
                keep.append(gid)
                n += int((g["group_id"] == gid).sum())
                if n >= cap:
                    break
        df = df[df["group_id"].isin(set(keep))]
    df = df.sort_values("image_id").reset_index(drop=True)
    df.attrs["info"] = {"n_ground_truth_rows": n_gt, "n_missing_image_files": n_missing_images,
                        "n_dropped_by_label_policy": n_dropped_by_label_policy}
    return df[RECORD_COLUMNS]


def audit(df: pd.DataFrame, info: dict) -> pd.DataFrame:
    rows = []
    for prov, g in df.groupby("provenance"):
        r = {"provenance": prov, "n_images": len(g), "n_lesion_groups": g["group_id"].nunique(),
             "malignant_fraction": round(float(g["label"].mean()), 4),
             "width_median": float(g["width"].median()), "height_median": float(g["height"].median()),
             "frac_lesion_id_known": round(float(g["group_reliable"].mean()), 3),
             "frac_age_known": round(float(g["age_approx"].notna().mean()), 3),
             "frac_site_known": round(float(g["anatom_site_general"].notna().mean()), 3)}
        for c in CLASS_COLUMNS:
            r[f"n_{c}"] = int((g["class8"] == c).sum())
        r["rules_used"] = ",".join(f"{k}:{v}" for k, v in g["provenance_rule"].value_counts().items())
        rows.append(r)
    out = pd.DataFrame(rows)
    return out


def run_module1(cfg, force: bool = False) -> pd.DataFrame:
    out = results_dir(cfg, 1)
    dcfg = cfg["data"]["isic2019"]
    df = build_records(dcfg, cfg["project"]["seed"])
    info = df.attrs.get("info", {})
    df.to_csv(out / "records.csv", index=False)
    aud = audit(df, info)
    aud.to_csv(out / "dataset_audit.csv", index=False)

    both = df[df["prov_by_prefix"].notna()]
    cross = pd.crosstab(both["prov_by_prefix"], both["prov_by_size"]) if len(both) else pd.DataFrame()
    cross.to_csv(out / "provenance_crosstab.csv")
    agree = float((both["prov_by_prefix"] == both["prov_by_size"]).mean()) if len(both) else float("nan")
    summary = {"n_images_after_filtering": len(df), "n_ground_truth_rows": info.get("n_ground_truth_rows"),
               "n_missing_image_files": info.get("n_missing_image_files"),
               "prefix_vs_size_agreement": agree,
               "note": "ISIC 2019 training has 25,331 images in total; AK images are excluded by default (ak_policy)"}
    save_json(summary, out / "module1_summary.json")
    log.info("\n" + aud[["provenance", "n_images", "n_lesion_groups", "malignant_fraction", "width_median", "height_median", "rules_used"]].to_string(index=False))
    if len(both) and agree < 0.95:
        log.warning(f"lesion_id prefix and image size agree on only {agree:.1%} of images. Check provenance_crosstab.csv before trusting the three sites.")
    if info.get("n_missing_image_files"):
        log.warning(f"{info['n_missing_image_files']} ground-truth rows have no image file")
    log.info(f"Module 1 done -> {out}")
    return df
