"""Tiny throw-away files so the CODE can be tested without the real ISIC download.
These fixtures exist only for tests; the project itself never uses synthetic data."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

SITES_FOR_BODY = ["anterior torso", "upper extremity", "posterior torso", "lower extremity", "head/neck"]


def _lesion(w, h, malignant, rng):
    img = Image.new("RGB", (w, h), (205, 155, 135))
    arr = np.array(img).astype(np.int16) + rng.integers(-12, 12, (h, w, 3))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    r = (0.30 if malignant else 0.18) * min(w, h)
    cx, cy = w / 2 + rng.uniform(-3, 3), h / 2 + rng.uniform(-3, 3)
    col = (80, 50, 45) if malignant else (150, 105, 95)
    d = ImageDraw.Draw(img)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    return img, m


@pytest.fixture()
def isic_files(tmp_path):
    rng = np.random.default_rng(0)
    imgs, masks = tmp_path / "images" / "nested", tmp_path / "masks"
    imgs.mkdir(parents=True)
    masks.mkdir()
    gt_rows, meta_rows = [], []
    mal_cls, ben_cls = ["MEL", "BCC", "SCC"], ["NV", "BKL", "DF", "VASC"]
    counter = [0]

    def add(prov, n, size_fn, lesion_prefix, per_lesion, mask_first):
        for i in range(n):
            counter[0] += 1
            iid = f"ISIC_{counter[0]:07d}"
            malignant = (i // per_lesion) % 2 == 0
            cls = "AK" if (i % 17 == 5) else (rng.choice(mal_cls) if malignant else rng.choice(ben_cls))
            w, h = size_fn(i)
            img, m = _lesion(w, h, malignant and cls != "AK", rng)
            img.save(imgs / f"{iid}.jpg", quality=95)
            if i < mask_first:
                m.save(masks / f"{iid}_segmentation.png")
            row = {c: 0.0 for c in ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]}
            row[cls] = 1.0
            gt_rows.append({"image": iid, **row})
            lid = f"{lesion_prefix}_{i // per_lesion:07d}" if lesion_prefix else np.nan
            meta_rows.append({"image": iid, "age_approx": float(rng.choice([25, 35, 40, 55, 65, 70, 80])),
                              "anatom_site_general": SITES_FOR_BODY[int(rng.integers(0, 5))], "lesion_id": lid, "sex": "female"})

    add("HAM", 90, lambda i: (120, 90), "HAM", 2, 40)
    add("BCN", 160, lambda i: (128, 128), "BCN", 1, 0)
    add("MSK", 50, lambda i: (100 + 3 * (i % 7), 104 + 2 * (i % 5)), None, 1, 20)
    pd.DataFrame(gt_rows).to_csv(tmp_path / "gt.csv", index=False)
    pd.DataFrame(meta_rows).to_csv(tmp_path / "meta.csv", index=False)
    return tmp_path


@pytest.fixture()
def cfg(isic_files, tmp_path):
    return {
        "project": {"seed": 0, "results_dir": str(tmp_path / "results"), "cache_dir": str(tmp_path / "cache")},
        "data": {"isic2019": {"images_dir": str(isic_files / "images"), "ground_truth_csv": str(isic_files / "gt.csv"),
                              "metadata_csv": str(isic_files / "meta.csv"), "masks_dir": str(isic_files / "masks"),
                              "malignant_classes": ["MEL", "BCC", "SCC"], "benign_classes": ["NV", "BKL", "DF", "VASC"],
                              "ak_policy": "exclude", "size_rules": {"HAM": [120, 90], "BCN": [128, 128]}, "other_name": "MSK"}},
        "masks": {"preview_n": 3},
        "preprocess": {"image_size": 64, "resize_mode": "center_crop", "workers": 2, "preview_n": 4},
        "sites": {"site_seed": 0, "real": {"S1": {"provenance": "HAM"}, "S2": {"provenance": "BCN"}, "S3": {"provenance": "MSK"}},
                  "shifted": {"source_site": "S2",
                              "S4": {"age_range": [0, 45], "anatom_sites": None, "malignant_prior": 0.3, "fraction_of_source": 0.12},
                              "S5": {"age_range": [60, 120], "anatom_sites": None, "malignant_prior": 0.7, "fraction_of_source": 0.12}},
                  "artifact": {"S6": {"copy_of": "S1"}}},
        "splits": {"seeds": [0, 1], "fractions": [0.7, 0.15, 0.15]},
        "artifact": {"site": "S6", "kind": "ruler", "p_malignant": 0.8, "p_benign": 0.2, "seed": 0},
        "model": {"pretrained": False, "site_dim": 4},
        "train": {"epochs": 2, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 8, "patience": 2, "num_workers": 0, "max_batches": 3, "device": "cpu"},
        "central": {"sites": ["S1", "S2", "S3"]},
        "fl": {"clients": ["S1", "S2", "S3"], "rounds": 2, "local_epochs": 1, "lr": 1e-3, "batch_size": 8, "eval_every": 1, "max_batches": 2,
               "ditto_mu": 0.1, "ditto_local_epochs": 1, "select": "best_val"},
        "explain": {"per_site_per_class": 2, "ig_steps": 4, "target": "malignant", "batch_size": 4, "overlay_images": 3},
    }


@pytest.fixture()
def data_ready(cfg):
    from sfx.data.artifacts import run_module5
    from sfx.data.isic import run_module1
    from sfx.data.masks import run_module2
    from sfx.data.preprocess import run_module3
    from sfx.data.sites import run_module4
    for f in (run_module1, run_module2, run_module3, run_module4, run_module5):
        f(cfg)
    return cfg
