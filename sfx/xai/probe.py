"""MODULE 10: the fixed probe set and heatmap computation for every site's model.

The probe set is a fixed list of test images drawn from ALL sites (same images for every model), so heatmaps from
different site models are directly comparable. Planted artifacts are applied to the artifact site exactly as in training."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from tqdm import tqdm

from sfx.data.dataset import SiteDataset, make_loader, site_names
from sfx.models.resnet import SkinNet
from sfx.train.evaluation import artifact_transform
from sfx.train.registry import list_site_models, load_model_file, load_site_model, run_dir
from sfx.train.trainer import get_device
from sfx.utils.config import explain_dir, results_dir
from sfx.utils.io import save_json
from sfx.utils.log import get_logger
from sfx.viz import save_image_grid
from sfx.xai.gradcam import grad_cam
from sfx.xai.ig import integrated_gradients

log = get_logger()


def build_probe_set(cfg, seed: int = 0, per_site_per_class: int = 8) -> pd.DataFrame:
    """Stratified, seeded sample of TEST images per site and class. Same list for every model."""
    members = pd.read_csv(results_dir(cfg, 4) / "site_membership.csv")
    splits = pd.read_csv(results_dir(cfg, 4) / "splits.csv")
    test = members.merge(splits[splits["seed"] == seed][["uid", "split"]], on="uid")
    test = test[test["split"] == "test"]
    rng = np.random.default_rng(1000 + seed)
    parts = []
    for (site, label), g in test.groupby(["site", "label"]):
        k = min(per_site_per_class, len(g))
        parts.append(g.iloc[rng.choice(len(g), size=k, replace=False)])
    probe = pd.concat(parts).sort_values(["site", "label", "uid"]).reset_index(drop=True)
    return probe[["uid", "orig_uid", "site", "site_type", "label", "has_mask"]]


def load_models_for_setup(cfg, setup: str, seed: int, device) -> Dict[str, Tuple[SkinNet, Optional[int]]]:
    """{tag: (model, forced site index or None)}. Tags are the sites whose model it is; 'global' for a single shared model."""
    d = run_dir(cfg, setup, seed, create=False)
    if setup == "central":
        return {"global": (load_model_file(d / "models" / "global.pt", device), None)}
    if setup == "fedavg":
        return {"global": (load_model_file(d / "models" / "global.pt", device), None)}
    if setup == "site_conditioned":
        m = load_model_file(d / "models" / "global.pt", device)
        sites = site_names(cfg)
        wanted = cfg.get("explain", {}).get("model_sites") or cfg.get("central", {}).get("sites", sites)
        return {s: (m, sites.index(s)) for s in wanted if s in sites}
    tags = list_site_models(cfg, setup, seed)
    if not tags:
        raise FileNotFoundError(f"No site models found for setup '{setup}' seed {seed} in {d}")
    return {t: (load_site_model(cfg, setup, seed, t, device), None) for t in tags}


def compute_probe_heatmaps(model: SkinNet, cfg, probe: pd.DataFrame, seed: int, method: str, device,
                           forced_site_idx: Optional[int] = None, target: str = "malignant", ig_steps: int = 16,
                           batch_size: int = 16, cam_relu: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Heatmaps (N,S,S) float32 and malignant probabilities (N,) for the probe images, in probe order."""
    tf = artifact_transform(cfg)
    maps: Dict[str, np.ndarray] = {}
    probs: Dict[str, float] = {}
    model.to(device).eval()
    for site, g in probe.groupby("site"):
        ds = SiteDataset(cfg, site, "test", seed, transform=tf, uids=g["uid"].tolist())
        for batch in make_loader(ds, batch_size):
            x = batch["image"].to(device)
            sidx = batch["site_idx"].to(device) if forced_site_idx is None else torch.full((x.shape[0],), forced_site_idx, dtype=torch.long, device=device)
            if method == "gradcam":
                h = grad_cam(model, x, sidx, target, relu=cam_relu)
            elif method == "ig":
                h = integrated_gradients(model, x, sidx, target, steps=ig_steps)
            else:
                raise ValueError("method must be 'gradcam' or 'ig'")
            with torch.no_grad():
                p = torch.softmax(model(x, sidx), 1)[:, 1].cpu().numpy()
            for u, hm, pi in zip(batch["uid"], h.cpu().numpy(), p):
                maps[u], probs[u] = hm, float(pi)
    order = probe["uid"].tolist()
    return np.stack([maps[u] for u in order]).astype(np.float32), np.array([probs[u] for u in order])


def spearman_flat(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a.ravel(), b.ravel())[0])


def randomization_check(model: SkinNet, cfg, probe: pd.DataFrame, seed: int, device, forced_site_idx, n: int = 12) -> dict:
    """Sanity check (Adebayo et al. 2018): heatmaps of the trained model must differ from those of a randomly initialised network.
    A mean rank correlation near 1 would mean the method ignores what the model learned."""
    sub = probe.groupby("site").head(max(1, n // max(probe["site"].nunique(), 1))).reset_index(drop=True)
    trained, _ = compute_probe_heatmaps(model, cfg, sub, seed, "gradcam", device, forced_site_idx, cam_relu=False)
    rnd = SkinNet(pretrained=False, n_sites=model.n_sites, site_dim=model.site_dim).to(device).eval()
    torch.manual_seed(12345)
    for m in rnd.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    randomized, _ = compute_probe_heatmaps(rnd, cfg, sub, seed, "gradcam", device, forced_site_idx, cam_relu=False)
    rho = [spearman_flat(a, b) for a, b in zip(trained, randomized)]
    valid = [r for r in rho if not np.isnan(r)]
    return {"n_images": len(sub), "n_valid": len(valid), "mean_spearman_trained_vs_random": float(np.mean(valid)) if valid else float("nan"), "per_image": rho}


def run_module10(cfg, setup: str, seed: int = 0, methods: Sequence[str] = ("gradcam", "ig"), device=None) -> dict:
    device = device or get_device(cfg)
    ex = {"per_site_per_class": 8, "ig_steps": 16, "target": "malignant", "batch_size": 16, "overlay_images": 6}
    ex.update(cfg.get("explain", {}))
    out = explain_dir(cfg) / f"{setup}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    probe = build_probe_set(cfg, seed, int(ex["per_site_per_class"]))
    probe.to_csv(out / "probe_set.csv", index=False)
    models = load_models_for_setup(cfg, setup, seed, device)
    log.info(f"[explain {setup}] {len(probe)} probe images x {len(models)} model(s) x methods {list(methods)}")

    summary, prob_rows = {"setup": setup, "seed": seed, "tags": list(models), "methods": list(methods)}, []
    cams_for_plot = {}
    for method in methods:
        arrays = {}
        for tag, (model, fidx) in tqdm(models.items(), desc=f"{method}", leave=False):
            h, p = compute_probe_heatmaps(model, cfg, probe, seed, method, device, fidx, ex["target"], int(ex["ig_steps"]), int(ex["batch_size"]))
            arrays[tag] = h.astype(np.float16)
            if method == "gradcam":
                cams_for_plot[tag] = h
                prob_rows += [{"model": tag, "uid": u, "prob_malignant": float(pi)} for u, pi in zip(probe["uid"], p)]
        np.savez_compressed(out / f"heatmaps_{method}.npz", uids=probe["uid"].to_numpy(), **arrays)
    pd.DataFrame(prob_rows).to_csv(out / "probe_predictions.csv", index=False)

    first_tag = next(iter(models))
    chk = randomization_check(models[first_tag][0], cfg, probe, seed, device, models[first_tag][1])
    summary["randomization_check"] = {k: v for k, v in chk.items() if k != "per_image"}
    log.info(f"sanity check: mean rank correlation trained vs random network = {summary['randomization_check']['mean_spearman_trained_vs_random']:.3f} (should be well below 1)")

    # overlays: rows = probe images, columns = model of each site
    images_ds = {}
    probe_small = probe.groupby("site").head(1).head(int(ex["overlay_images"])).reset_index()
    items, heats = [], []
    tf = artifact_transform(cfg)
    for _, r in probe_small.iterrows():
        ds = images_ds.setdefault(r["site"], SiteDataset(cfg, r["site"], "test", seed, transform=tf, uids=[r["uid"]]))
        item = ds[0]
        img = (item["image"] * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1) + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)).clamp(0, 1).permute(1, 2, 0).numpy()
        mask = item["mask"][0].numpy() if item["has_mask"] else None
        j = int(probe.index[probe["uid"] == r["uid"]][0])
        for tag in models:
            items.append((img, item["box"].numpy() if item["has_box"] else None, mask, f"image {r['site']} (y={int(r['label'])}) | model {tag}"))
            heats.append(cams_for_plot[tag][j])
    save_image_grid(items, out / "overlay_gradcam.png", ncols=len(models), heat=heats, title=f"Grad-CAM on the probe images: rows = images, columns = site models ({setup}); yellow = expert lesion mask")
    save_json(summary, out / "summary.json")
    log.info(f"Module 10 done -> {out}")
    return summary
