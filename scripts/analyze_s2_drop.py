"""Why does S2 AUC drop under selective consistency?  Cheap analysis on saved models (no training).

    python scripts/analyze_s2_drop.py --out results_v2/s2_analysis

For every split seed and every (baseline vs variant) pair of FedAvg+S6 models, on the SAME S2 test images (and the other sites for context):
  H1 sampling noise      paired bootstrap CI of AUC(variant) - AUC(baseline) on S2, and the same on S1/S3/S4/S5; training-seed spread of the baseline itself.
  H2 ranking vs threshold  AUC difference vs shifts of mean P(malignant) per true class and sensitivity/specificity at 0.5 on S2.
  H3 BatchNorm contamination  the SC reference pass is run in train mode and updates BatchNorm running statistics with the variant images; compare how far the
                          BN running statistics and the conv weights of each variant moved from the baseline (relative L2), per layer group.
Writes s2_analysis.json / .csv. Descriptive: two training seeds, one split per seed."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from artifact_experiment import probs
from sfx.data.dataset import SiteDataset, make_loader
from sfx.metrics.prediction import compute_metrics
from sfx.train.evaluation import artifact_transform
from sfx.train.registry import load_model_file
from sfx.utils.config import load_config


def site_data(cfg, site, seed):
    ds = SiteDataset(cfg, site, "test", seed, transform=artifact_transform(cfg))
    xs, ys = [], []
    for b in make_loader(ds, 64):
        xs.append(b["image"]); ys.append(b["label"])
    return torch.cat(xs), torch.cat(ys).numpy()


def paired_auc_ci(y, pa, pb, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    return float(roc_auc_score(y, pa) - roc_auc_score(y, pb)), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def bn_drift(base, other):
    """relative L2 distance of BatchNorm running stats / BN affine params / conv+linear weights between two models."""
    sb, so = base.state_dict(), other.state_dict()
    groups = {"bn_running_mean": [], "bn_running_var": [], "bn_affine": [], "conv_linear_weights": []}
    for k in sb:
        if not sb[k].is_floating_point():
            continue
        d = (so[k] - sb[k]).norm() / (sb[k].norm() + 1e-12)
        if k.endswith("running_mean"):
            groups["bn_running_mean"].append(float(d))
        elif k.endswith("running_var"):
            groups["bn_running_var"].append(float(d))
        elif ("bn" in k or "downsample.1" in k) and (k.endswith("weight") or k.endswith("bias")):
            groups["bn_affine"].append(float(d))
        elif k.endswith("weight") and ("conv" in k or "downsample.0" in k or k.startswith("head")):
            groups["conv_linear_weights"].append(float(d))
    return {g: float(np.mean(v)) for g, v in groups.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v1_cpu.yaml")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--out", default="results_v2/s2_analysis")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = load_config(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    variants = {"pred-only": "runs_s6client_sc_predonly", "localised": "runs_s6client_sc_region", "whole-map": "runs_s6client_sc"}
    R, rows = {}, []
    for sd in [int(s) for s in a.seeds.split(",")]:
        base_p = Path(f"results_v1/runs_s6client/fedavg_seed{sd}/models/global.pt")
        if not base_p.exists():
            continue
        base = load_model_file(base_p)
        data = {s: site_data(cfg, s, sd) for s in ("S1", "S2", "S3", "S4", "S5")}
        pb = {s: probs(base, x) for s, (x, y) in data.items()}
        R[sd] = {"n_test": {s: int(len(y)) for s, (x, y) in data.items()}, "n_malignant": {s: int(y.sum()) for s, (x, y) in data.items()}, "variants": {}}
        for vn, vd in variants.items():
            vp = Path(f"results_v1/{vd}/fedavg_seed{sd}/models/global.pt")
            if not vp.exists():
                continue
            m = load_model_file(vp)
            r = {"bn_and_weight_drift_from_baseline": bn_drift(base, m), "sites": {}}
            for s, (x, y) in data.items():
                pv = probs(m, x)
                d, lo, hi = paired_auc_ci(y, pv, pb[s])
                mb, mv = compute_metrics(y, pb[s]), compute_metrics(y, pv)
                r["sites"][s] = {"dAUC": d, "dAUC_lo": lo, "dAUC_hi": hi, "AUC_base": mb["auc"], "AUC_var": mv["auc"],
                                 "dmeanP_malignant_class": float(pv[y == 1].mean() - pb[s][y == 1].mean()), "dmeanP_benign_class": float(pv[y == 0].mean() - pb[s][y == 0].mean()),
                                 "dSens": mv["sensitivity"] - mb["sensitivity"], "dSpec": mv["specificity"] - mb["specificity"]}
                rows.append({"split_seed": sd, "variant": vn, "site": s, **r["sites"][s]})
            R[sd]["variants"][vn] = r
    json.dump(R, open(out / "s2_analysis.json", "w"), indent=2)
    df = pd.DataFrame(rows)
    df.to_csv(out / "s2_analysis.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))
    for sd, v in R.items():
        for vn, r in v["variants"].items():
            print(sd, vn, {k: round(x, 3) for k, x in r["bn_and_weight_drift_from_baseline"].items()})


if __name__ == "__main__":
    main()
