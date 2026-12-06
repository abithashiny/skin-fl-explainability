"""STAGE 6 (first version): controlled, PAIRED artifact experiment on the S6 test images.

    python scripts/artifact_experiment.py --config configs/v1_cpu.yaml --runs results_v1/runs --out results_v1/artifact_experiment

Design
  Same underlying S6 test images evaluated under four conditions:
    none     artifact removed (clean copy)            planted  artifact as in training (P(art|malignant)=0.8, P(art|benign)=0.2)
    flipped  association reversed (art where it was absent, absent where it was present)
    moved    the planted ruler drawn on the PERPENDICULAR (adjacent) image edge: same size/shape, different position; overlaps the original
             position only at the image corner (the design check reports the overlap)
  Models (each evaluated on identical images):
    local_S6   trained on S6 train split = WITH the artifact shortcut available
    local_S1   trained on S1 train split = the SAME lesions/splits WITHOUT the artifact (control)
    central, fedavg, (fedavg_s6 if present)  global models; central/fedavg never saw S6 data
  Measures (paired by image)
    * AUC per condition, paired bootstrap CI of AUC(planted)-AUC(none) and AUC(flipped)-AUC(planted)
    * mean change of P(malignant), planted - none, with paired bootstrap CI and Wilcoxon signed-rank p, overall and by true label
    * share of images whose predicted class flips when the artifact is removed
    * explanations on a stratified subset of artifact-bearing images: attribution mass inside the artifact region relative to its
      area (1 = uniform), whether that mass FOLLOWS the artifact when it is moved, and map divergence (1 - Spearman) between
      clean and artifact-bearing images (Grad-CAM layer4, Integrated Gradients).
Reading rule: a prediction change shows reliance on the artifact; attribution inside the artifact region is a separate observation
and neither implies the other. Only local_S6 is expected to show reliance; local_S1 is the control. This is ONE seed, one artifact
type (ruler): descriptive evidence, no causal claim beyond this intervention."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

from diagnose_heatmaps import raw_cam
from sfx.data.artifacts import MovedRuler, PlantedArtifact, build_artifact
from sfx.data.dataset import SiteDataset, make_loader
from sfx.train.registry import load_model_file
from sfx.utils.config import load_config
from sfx.viz import save_image_grid
from sfx.xai.ig import integrated_gradients


def gather(cfg, site, tf, seed=0):
    ds = SiteDataset(cfg, site, "test", seed, transform=tf)
    xs, ys, am, uids = [], [], [], []
    for b in make_loader(ds, 64):
        xs.append(b["image"]); ys.append(b["label"]); am.append(b["artifact_mask"][:, 0]); uids += list(b["uid"])
    return torch.cat(xs), torch.cat(ys).numpy(), torch.cat(am).numpy() > 0.5, uids


@torch.no_grad()
def probs(model, x):
    model.eval()
    return torch.cat([torch.softmax(model(x[i:i + 64], None), 1)[:, 1] for i in range(0, len(x), 64)]).numpy()


def boot_ci(vals, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(vals, float)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return float(v.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def paired_auc_diff(y, pa, pb, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    point = roc_auc_score(y, pa) - roc_auc_score(y, pb)
    return float(point), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def region_ratio(h, region):
    tot = h.reshape(len(h), -1).sum(1)
    return np.where((tot > 0) & (region.reshape(len(h), -1).sum(1) > 0),
                    (np.array([h[i][region[i]].sum() for i in range(len(h))]) / np.maximum(tot, 1e-12)) / np.maximum(region.reshape(len(h), -1).mean(1), 1e-12), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v1_cpu.yaml")
    ap.add_argument("--runs", default="results_v1/runs")
    ap.add_argument("--extra", default="", help="extra models as name=path,name=path")
    ap.add_argument("--out", default="results_v1/artifact_experiment")
    ap.add_argument("--n-explain", type=int, default=120)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = load_config(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = Path(a.runs)
    paths = {"local_S6 (artifact in training)": runs / "local_seed0/models/local_S6.pt", "local_S1 (same lesions, no artifact)": runs / "local_seed0/models/local_S1.pt",
             "central": runs / "central_seed0/models/global.pt", "fedavg": runs / "fedavg_seed0/models/global.pt"}
    for kv in filter(None, a.extra.split(",")):
        k, v = kv.split("=")
        paths[k] = Path(v)
    models = {k: load_model_file(p) for k, p in paths.items() if Path(p).exists()}
    missing = [k for k, p in paths.items() if not Path(p).exists()]
    base = build_artifact(cfg)
    conds = {"none": base.with_mode("none"), "planted": base, "flipped": base.with_mode("flipped"),
             "moved": MovedRuler(base.kind, base.sites, base.p_pos, base.p_neg, base.seed, "planted")}
    data = {c: gather(cfg, "S6", tf) for c, tf in conds.items()}
    y = data["none"][1]
    assert all((data[c][1] == y).all() and data[c][3] == data["none"][3] for c in conds), "conditions must contain the same images in the same order"
    planted_mask = data["planted"][2]
    has_art = planted_mask.reshape(len(y), -1).any(1)
    check = {"n_images": int(len(y)), "n_malignant": int(y.sum()), "P(artifact|malignant) in this test set": float(has_art[y == 1].mean()), "P(artifact|benign) in this test set": float(has_art[y == 0].mean()),
             "artifact_pixels_frac_median": float(planted_mask[has_art].mean(axis=(1, 2)).mean()),
             "moved_region_overlap_with_planted_region": float((data["moved"][2] & planted_mask).sum() / max(data["moved"][2].sum(), 1)),
             "images_changed_vs_clean(planted)": float((data["planted"][0] != data["none"][0]).reshape(len(y), -1).any(1).float().mean()),
             "images_changed_vs_clean(none)": 0.0, "missing_models": missing}
    R = {"design_check": check, "models": {}}
    rows = []
    P = {}
    for name, m in models.items():
        p = {c: probs(m, data[c][0]) for c in conds}
        P[name] = p
        r = {"auc": {c: float(roc_auc_score(y, p[c])) for c in conds}}
        r["auc_planted_minus_none"] = paired_auc_diff(y, p["planted"], p["none"])
        r["auc_planted_minus_flipped"] = paired_auc_diff(y, p["planted"], p["flipped"])
        r["auc_planted_minus_moved"] = paired_auc_diff(y, p["planted"], p["moved"])
        d = p["planted"] - p["none"]
        r["mean_dP_planted_minus_none"] = dict(zip(("mean", "lo", "hi"), boot_ci(d)))
        r["wilcoxon_p_planted_vs_none"] = float(wilcoxon(p["planted"], p["none"]).pvalue)
        r["dP_by_label"] = {str(l): dict(zip(("mean", "lo", "hi"), boot_ci(d[y == l]))) for l in (0, 1)}
        r["dP_only_images_with_artifact"] = dict(zip(("mean", "lo", "hi"), boot_ci(d[has_art])))
        r["dP_flipped_minus_planted_by_label"] = {str(l): dict(zip(("mean", "lo", "hi"), boot_ci((p["flipped"] - p["planted"])[y == l]))) for l in (0, 1)}
        r["pred_flip_rate_when_artifact_removed(images with artifact)"] = float(((p["planted"] >= .5) != (p["none"] >= .5))[has_art].mean())
        r["moved_dP_vs_none_images_with_artifact"] = dict(zip(("mean", "lo", "hi"), boot_ci((p["moved"] - p["none"])[has_art])))
        R["models"][name] = r
        rows.append({"model": name, **{f"auc_{c}": r["auc"][c] for c in conds}, "dAUC_planted-none": r["auc_planted_minus_none"][0], "dAUC_ci_lo": r["auc_planted_minus_none"][1], "dAUC_ci_hi": r["auc_planted_minus_none"][2],
                     "dAUC_planted-flipped": r["auc_planted_minus_flipped"][0], "dP_planted-none": r["mean_dP_planted_minus_none"]["mean"],
                     "dP_ci_lo": r["mean_dP_planted_minus_none"]["lo"], "dP_ci_hi": r["mean_dP_planted_minus_none"]["hi"], "wilcoxon_p": r["wilcoxon_p_planted_vs_none"],
                     "pred_flip_rate": r["pred_flip_rate_when_artifact_removed(images with artifact)"]})
    pd.DataFrame(rows).to_csv(out / "prediction_effects.csv", index=False)

    # ---- explanations on a stratified subset of artifact-bearing images ----
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.permutation(np.where(has_art & (y == l))[0])[:a.n_explain // 2] for l in (0, 1)])
    mv = data["moved"][2][idx]
    pl = planted_mask[idx]
    ex = {}
    for name, m in models.items():
        e = {}
        for meth in ("gradcam", "ig"):
            maps = {}
            for c in ("none", "planted", "moved"):
                x = data[c][0][idx]
                if meth == "gradcam":
                    maps[c] = torch.cat([raw_cam(m, x[i:i + 32], m.layer4[-1]) for i in range(0, len(x), 32)]).numpy()
                else:
                    maps[c] = torch.cat([integrated_gradients(m, x[i:i + 8], None, "malignant", steps=16) for i in range(0, len(x), 8)]).numpy()
            ratio_pl = region_ratio(maps["planted"], pl)
            ratio_none_same_region = region_ratio(maps["none"], pl)
            ratio_mv_in_moved = region_ratio(maps["moved"], mv)
            ratio_mv_in_old = region_ratio(maps["moved"], pl)
            div = [1 - spearmanr(maps["none"][i].ravel(), maps["planted"][i].ravel())[0] if maps["none"][i].std() > 0 and maps["planted"][i].std() > 0 else np.nan for i in range(len(idx))]
            e[meth] = {"mass_in_artifact_region/area: planted image": float(np.nanmean(ratio_pl)), "same region, clean image": float(np.nanmean(ratio_none_same_region)),
                       "moved image, at NEW position": float(np.nanmean(ratio_mv_in_moved)), "moved image, at OLD position": float(np.nanmean(ratio_mv_in_old)),
                       "map divergence 1-Spearman(clean, planted)": float(np.nanmean(div)),
                       "paired diff planted-minus-clean mass ratio": dict(zip(("mean", "lo", "hi"), boot_ci((ratio_pl - ratio_none_same_region)[np.isfinite(ratio_pl) & np.isfinite(ratio_none_same_region)]))),
                       "n_valid_pairs (maps non-zero in both conditions)": int((np.isfinite(ratio_pl) & np.isfinite(ratio_none_same_region)).sum()), "n_images": int(len(idx))}
            if name.startswith("local_S6") and meth == "gradcam":
                maps_keep = maps
        ex[name] = e
    R["explanations"] = {"n_images": int(len(idx)), "note": "mass ratio 1 = attribution proportional to area; >1 = enriched; subset = artifact-bearing S6 test images, stratified by label", "models": ex}

    # figure: local_S6 vs local_S1 on 3 images x (clean, planted, moved)
    items, heats = [], []
    k6, k1 = [k for k in models if k.startswith("local_S6")][0], [k for k in models if k.startswith("local_S1")][0]
    for j in range(3):
        i = idx[j * 17]
        for nm in (k6, k1):
            for c in ("none", "planted", "moved"):
                x = data[c][0][i:i + 1]
                h = raw_cam(models[nm], x, models[nm].layer4[-1]).numpy()[0]
                img = (x[0] * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1) + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)).clamp(0, 1).permute(1, 2, 0).numpy()
                items.append((img, None, data[c][2][i], f"{nm[:8]} | {c} | P(mal)={P[nm][c][i]:.2f} y={y[i]}"))
                heats.append(h / max(h.max(), 1e-12))
    save_image_grid(items, out / "paired_examples.png", ncols=6, heat=heats, title="Grad-CAM (L4) on the same S6 test image: clean / planted / moved. Yellow = artifact region")
    json.dump(R, open(out / "artifact_experiment.json", "w"), indent=2)
    print(json.dumps(R["design_check"], indent=1))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(json.dumps({n: e for n, e in R["explanations"]["models"].items()}, indent=1)[:5000])


if __name__ == "__main__":
    main()
