"""STAGE 5: why do some heatmaps concentrate on image borders? Tests each candidate cause SEPARATELY. Read-only on models/data.

    python scripts/diagnose_heatmaps.py --config configs/default.yaml --runs results/runs --out reports/heatmap_diagnostics

Border enrichment = (attribution mass in the outer frame / total mass) / (frame area fraction).  1.0 = uniform, >1 = border-heavy.
Frame width = 15% of the image on each side (frame area = 51%).
Experiments
  E1 alignment        : map(shifted/flipped image) vs shifted/flipped map(image). A misaligned map would not follow the image.
  E2 content-free     : constant-gray and noise inputs. Border enrichment there is an ARCHITECTURE/padding effect, not evidence.
  E3 probe images     : enrichment by model, method, target class, layer (layer4 7x7 vs layer3 14x14), normalized vs raw map.
  E4 image content    : does border attribution track dark/vignetted borders of the actual photo? (Spearman)
  E5 planted artifact : S6 images with vs without the planted ruler: border enrichment, attribution inside the artifact region.
  E6 lesion mass      : expert-mask images (S3 test only): attribution mass inside lesion / lesion area fraction (>1 = lesion-focused).
Nothing here edits a heatmap; the numbers describe the model as it is."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from sfx.data.dataset import IMAGENET_MEAN, IMAGENET_STD, SiteDataset, make_loader
from sfx.models.resnet import SkinNet
from sfx.train.evaluation import artifact_transform
from sfx.train.registry import load_model_file
from sfx.utils.config import load_config
from sfx.viz import save_image_grid
from sfx.xai.gradcam import grad_cam, normalize_maps
from sfx.xai.ig import integrated_gradients

FRAME = 0.15


def frame_mask(S: int) -> np.ndarray:
    w = int(round(FRAME * S))
    m = np.ones((S, S), bool)
    m[w:S - w, w:S - w] = False
    return m


def border_enrichment(h: np.ndarray) -> np.ndarray:
    """h: (N,S,S) non-negative maps -> (N,) enrichment; NaN for all-zero maps."""
    fm = frame_mask(h.shape[-1])
    tot = h.reshape(len(h), -1).sum(1)
    inside = h[:, fm].sum(1)
    return np.where(tot > 0, (inside / np.maximum(tot, 1e-12)) / fm.mean(), np.nan)


def raw_cam(model: SkinNet, x, layer, target="malignant", relu=True):
    """Un-normalized Grad-CAM at an arbitrary layer (B,S,S). target: malignant | benign | pred."""
    store = {}
    hd = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    model.eval()
    try:
        with torch.enable_grad():
            x = x.detach().clone().requires_grad_(True)
            logits = model(x, None)
            cls = {"malignant": torch.ones, "benign": torch.zeros}.get(target)
            idx = cls(len(x), dtype=torch.long) if cls else logits.argmax(1)
            g = torch.autograd.grad(logits.gather(1, idx[:, None]).sum(), store["a"])[0]
    finally:
        hd.remove()
    cam = (g.mean((2, 3), keepdim=True) * store["a"]).sum(1, keepdim=True)
    cam = F.relu(cam) if relu else cam
    return F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0].detach()


def load_batch(cfg, probe: pd.DataFrame, seed=0, transform="cfg"):
    tf = artifact_transform(cfg) if transform == "cfg" else transform
    xs, meta = [], []
    for site, g in probe.groupby("site"):
        ds = SiteDataset(cfg, site, "test", seed, transform=tf, uids=g["uid"].tolist())
        for b in make_loader(ds, 16):
            xs.append(b["image"])
            for i in range(len(b["uid"])):
                meta.append({"uid": b["uid"][i], "site": site, "label": int(b["label"][i]), "mask": b["mask"][i, 0].numpy() if bool(b["has_mask"][i]) else None,
                             "artifact_mask": b["artifact_mask"][i, 0].numpy()})
    return torch.cat(xs), meta


def luminance(x: torch.Tensor) -> np.ndarray:
    img = (x * IMAGENET_STD + IMAGENET_MEAN).clamp(0, 1)
    return (0.299 * img[:, 0] + 0.587 * img[:, 1] + 0.114 * img[:, 2]).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--probe", default="results/module10/central_seed0/probe_set.csv")
    ap.add_argument("--setups", default="central,fedavg")
    ap.add_argument("--out", default="reports/heatmap_diagnostics")
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = load_config(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    probe = pd.read_csv(a.probe)
    x, meta = load_batch(cfg, probe)
    S = x.shape[-1]
    lum = luminance(x)
    fm = frame_mask(S)
    models = {s: load_model_file(Path(a.runs) / f"{s}_seed0" / "models" / "global.pt") for s in a.setups.split(",")}
    rnd = SkinNet(pretrained=False)
    torch.manual_seed(1)
    for m in rnd.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    models["random_init"] = rnd.eval()
    R = {"probe_n": len(x), "image_size": S, "frame": FRAME, "frame_area_fraction": float(fm.mean())}

    # ---- E1 alignment ----
    e1 = {}
    sub = x[:24]
    for name, m in models.items():
        base = raw_cam(m, sub, m.layer4[-1])
        flip = raw_cam(m, sub.flip(-1), m.layer4[-1])
        shifted = raw_cam(m, torch.roll(sub, 32, dims=-1), m.layer4[-1])
        rf = [np.corrcoef(a_.flatten(), b_.flatten())[0, 1] for a_, b_ in zip(flip.numpy(), base.flip(-1).numpy())]
        rs = [np.corrcoef(a_.flatten(), b_.flatten())[0, 1] for a_, b_ in zip(shifted.numpy(), torch.roll(base, 32, dims=-1).numpy())]
        rwrong = [np.corrcoef(a_.flatten(), b_.flatten())[0, 1] for a_, b_ in zip(flip.numpy(), base.numpy())]   # un-flipped comparison: should be LOWER than the aligned one
        e1[name] = {"corr_flip_aligned": float(np.nanmean(rf)), "corr_flip_unaligned_control": float(np.nanmean(rwrong)), "corr_shift32_aligned": float(np.nanmean(rs))}
    R["E1_alignment"] = e1

    # ---- E2 content-free inputs ----
    e2 = {}
    gray = torch.zeros(8, 3, S, S)
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(8, 3, S, S, generator=g) * 0.5
    for name, m in models.items():
        e2[name] = {k: float(np.nanmean(border_enrichment(raw_cam(m, inp, m.layer4[-1]).numpy()))) for k, inp in (("constant_gray", gray), ("noise", noise))}
    R["E2_content_free_border_enrichment"] = e2

    # ---- E3 probe images ----
    rows = []
    sites = np.array([m["site"] for m in meta])
    labels = np.array([m["label"] for m in meta])
    cams = {}
    for name, m in models.items():
        for target in ("malignant", "benign", "pred"):
            for lname, layer in (("layer4", m.layer4[-1]), ("layer3", m.layer3[-1])):
                h = torch.cat([raw_cam(m, x[i:i + 16], layer, target) for i in range(0, len(x), 16)]).numpy()
                be_raw = border_enrichment(h)
                be_norm = border_enrichment(normalize_maps(torch.from_numpy(h)).numpy())
                rows.append({"model": name, "method": "gradcam", "target": target, "layer": lname, "border_enrichment_raw": float(np.nanmean(be_raw)),
                             "border_enrichment_normalized": float(np.nanmean(be_norm)), "frac_images_enrichment>1": float(np.nanmean(be_raw > 1)), "n": int(np.isfinite(be_raw).sum())})
                if target == "malignant" and lname == "layer4":
                    cams[name] = h
        ig = torch.cat([integrated_gradients(m, x[i:i + 8], None, "malignant", steps=16) for i in range(0, len(x), 8)]).numpy()
        be = border_enrichment(ig)
        rows.append({"model": name, "method": "ig", "target": "malignant", "layer": "input", "border_enrichment_raw": float("nan"), "border_enrichment_normalized": float(np.nanmean(be)),
                     "frac_images_enrichment>1": float(np.nanmean(be > 1)), "n": int(np.isfinite(be).sum())})
        cams[name + "_ig"] = ig
    e3 = pd.DataFrame(rows)
    e3.to_csv(out / "E3_border_enrichment_by_condition.csv", index=False)
    per_site = []
    for name in models:
        for key, h in ((name, cams[name]), (name + "_ig", cams[name + "_ig"])):
            be = border_enrichment(h)
            for s in sorted(set(sites)):
                per_site.append({"model_method": key, "site": s, "border_enrichment_mean": float(np.nanmean(be[sites == s])), "n": int((sites == s).sum())})
    pd.DataFrame(per_site).to_csv(out / "E3_border_enrichment_by_site.csv", index=False)

    # ---- E4 image content ----
    dark = np.array([lum[i][fm].mean() - lum[i][~fm].mean() for i in range(len(x))])    # negative = border darker than centre
    e4 = {}
    for name in models:
        for key in (name, name + "_ig"):
            be = border_enrichment(cams[key])
            ok = np.isfinite(be)
            r, p = spearmanr(dark[ok], be[ok])
            e4[key] = {"spearman_border_darkness_vs_enrichment": float(r), "p": float(p), "n": int(ok.sum())}
    e4["note"] = "negative rho = darker borders go with MORE border attribution (model reacts to vignettes/dark corners)"
    R["E4_border_darkness_correlation"] = e4

    # ---- E5 planted artifact ----
    s6 = sites == "S6"
    art_present = np.array([m["artifact_mask"].any() for m in meta])
    e5 = {}
    for name in models:
        for key in (name, name + "_ig"):
            h = cams[key]
            be = border_enrichment(h)
            inart = np.full(len(h), np.nan)
            for i in np.where(s6 & art_present)[0]:
                am = meta[i]["artifact_mask"] > 0
                inart[i] = (h[i][am].sum() / max(h[i].sum(), 1e-12)) / am.mean()
            e5[key] = {"S6_with_artifact_border_enrichment": float(np.nanmean(be[s6 & art_present])), "S6_without_artifact_border_enrichment": float(np.nanmean(be[s6 & ~art_present])),
                       "S1_border_enrichment": float(np.nanmean(be[sites == "S1"])),
                       "mass_in_artifact_region_over_area_fraction": float(np.nanmean(inart)), "n_with_artifact": int((s6 & art_present).sum()), "n_without": int((s6 & ~art_present).sum())}
    e5["note"] = "ruler artifact sits on one image edge; a model that did not train on S6 should show ratio ~1 or less. Models here never trained on S6, so this is a NEGATIVE-control reading."
    R["E5_planted_artifact"] = e5

    # ---- E6 lesion mass on expert-mask images (S3 test) ----
    ds = SiteDataset(cfg, "S3", "test", 0, transform=artifact_transform(cfg))
    keep = [i for i in range(len(ds)) if ds.index.loc[int(ds.df.iloc[i]["cache_row"]), "has_mask"]]
    xm = torch.stack([ds[i]["image"] for i in keep])
    mk = np.stack([ds[i]["mask"][0].numpy() for i in keep]) > 0.5
    e6 = {"n_masked_images": len(keep), "mean_mask_area_fraction": float(mk.mean())}
    for name, m in models.items():
        h = torch.cat([raw_cam(m, xm[i:i + 16], m.layer4[-1]) for i in range(0, len(xm), 16)]).numpy()
        ig = torch.cat([integrated_gradients(m, xm[i:i + 8], None, "malignant", steps=16) for i in range(0, len(xm), 8)]).numpy()
        for key, hh in ((name + "_gradcam", h), (name + "_ig", ig)):
            ratio = np.array([(hh[i][mk[i]].sum() / max(hh[i].sum(), 1e-12)) / mk[i].mean() if hh[i].sum() > 0 else np.nan for i in range(len(hh))])
            e6[key] = {"mean_mass_inside_over_area": float(np.nanmean(ratio)), "median": float(np.nanmedian(ratio)), "frac_images_lesion_enriched(>1)": float(np.nanmean(ratio > 1))}
    e6["note"] = "S3 only, ~3% of data, some masks loose/truncated (see reports/02_manual_review.md): descriptive, not clinical correctness"
    R["E6_lesion_mass"] = e6

    # ---- figure: 6 probe images ----
    pick = [int(np.where(sites == s)[0][0]) for s in ("S1", "S2", "S3", "S5", "S6")] + [int(np.where(s6 & art_present)[0][0])]
    items, heats = [], []
    for i in pick:
        img = (x[i] * IMAGENET_STD[0] + IMAGENET_MEAN[0]).clamp(0, 1).permute(1, 2, 0).numpy()
        for key, lab in (("central", "central Grad-CAM L4"), ("fedavg", "FedAvg Grad-CAM L4"), ("central_ig", "central IG")):
            items.append((img, None, meta[i]["mask"], f"{meta[i]['site']} y={meta[i]['label']} | {lab}"))
            h = cams[key][i]
            heats.append(h / max(h.max(), 1e-12))
    save_image_grid(items, out / "heatmap_examples.png", ncols=3, heat=heats, title="Same images, different models/methods (maps min-max scaled per image for display only)")

    json.dump(R, open(out / "diagnostics.json", "w"), indent=2)
    print(json.dumps({k: R[k] for k in ("E1_alignment", "E2_content_free_border_enrichment", "E4_border_darkness_correlation", "E5_planted_artifact", "E6_lesion_mass")}, indent=1)[:6000])
    print(e3.round(3).to_string(index=False))
    print(pd.DataFrame(per_site).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
