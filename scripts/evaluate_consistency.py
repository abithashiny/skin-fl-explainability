"""Baseline vs selective-consistency (SC) evaluation on IDENTICAL test images and controlled artifact conditions.

    python scripts/evaluate_consistency.py --seed 0 --out results_v1/consistency_eval/seed0

Models (whatever exists is evaluated):
  FedAvg+S6 baseline / +SC / +SC prediction-only ablation, FedAvg without S6 (negative control), FedBN+S6 baseline / +SC (client S6 and client S1 models)
Test images: the S6 test split of the given split seed (artifact conditions none / planted / flipped / moved), 128 px.
Sections of the output (results.json, *.csv, results.md):
  A  classification per condition (AUC, sensitivity, specificity, balanced accuracy, F1, ECE) and per-site AUC S1..S6
  B  artifact sensitivity (paired by image): change of P(malignant) when the ruler is added, prediction flips, AUC drop when the association is reversed;
     BASELINE-vs-SC differences with paired bootstrap CIs (same resampled images for both models)
  C  explanation behaviour (Grad-CAM, malignant score, rectified + normalised map = the object the loss acts on): attribution mass on the ruler region
     relative to its area, stability = total-variation distance between maps of the clean and the artifact version (clean vs planted, clean vs moved)
  D  guards against 'better only because the maps got worse': null-map rate, normalised entropy, peak/mean, agreement (Spearman) between SC and baseline maps
     on CLEAN images, lesion-region mass on the S3 expert-mask test images (descriptive, masks are S3 only) next to a fixed centre-blob baseline
  E  site differences (FedBN client models): pairwise explanation / prediction divergence between clients on identical clean images, own-site AUC advantage
Everything is descriptive for one training seed per condition; CIs are bootstrap over images and ignore lesion clustering."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from artifact_experiment import boot_ci, gather, probs
from sfx.data.artifacts import MovedRuler, build_artifact
from sfx.data.dataset import SiteDataset, make_loader
from sfx.metrics.prediction import compute_metrics
from sfx.train.consistency import cam_to_map
from sfx.train.evaluation import artifact_transform
from sfx.train.registry import load_model_file
from sfx.utils.config import load_config
from sfx.xai.probe import build_probe_set


@torch.no_grad()
def cams(model, x, bs=64):
    """Un-normalised malignant Grad-CAM (B,h,w), identical to sfx.xai.gradcam up to scale (checked in tests)."""
    model.eval()
    return torch.cat([model.forward_cam(x[i:i + bs], None)[1] for i in range(0, len(x), bs)])


def maps(model, x, size):
    return cam_to_map(cams(model, x), size)          # (B,S,S), rectified, sum 1 (0 for a null map)


def tv(ma, mb):
    return 0.5 * (ma - mb).abs().flatten(1).sum(1)


def region_ratio(m, region):
    """mass inside region / area share. m (B,S,S) sums to 1 (or 0)."""
    reg = torch.from_numpy(region).float()
    return (m * reg).flatten(1).sum(1) / reg.flatten(1).mean(1).clamp_min(1e-9) * 1.0


def paired_boot_diff(fn_a, fn_b, n_items, n=1000, seed=0):
    """CI of mean(fn_a(i)) - mean(fn_b(i)) over images (same resamples). fn_* are per-image value arrays."""
    a, b = np.asarray(fn_a, float), np.asarray(fn_b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    rng = np.random.default_rng(seed)
    d = [(a[i] - b[i]).mean() for i in (rng.integers(0, len(a), len(a)) for _ in range(n))]
    return {"mean": float((a - b).mean()), "lo": float(np.quantile(d, 0.025)), "hi": float(np.quantile(d, 0.975)), "n": int(ok.sum())}


def entropy_norm(m):
    p = m.flatten(1).clamp_min(1e-12)
    return (-(p * p.log()).sum(1) / np.log(p.shape[1]))


def centre_blob(size, sigma_frac=0.25):
    yy, xx = np.mgrid[0:size, 0:size]
    g = np.exp(-(((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (2 * (sigma_frac * size) ** 2)))
    return torch.from_numpy(g / g.sum()).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v1_cpu.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base", default="results_v1/runs_s6client")
    ap.add_argument("--sc", default="results_v1/runs_s6client_sc")
    ap.add_argument("--abl", default="results_v1/runs_s6client_sc_predonly")
    ap.add_argument("--region", default="results_v1/runs_s6client_sc_region")
    ap.add_argument("--control", default="results_v1/runs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = load_config(a.config)
    sd = a.seed
    out = Path(a.out or f"results_v1/consistency_eval/seed{sd}")
    out.mkdir(parents=True, exist_ok=True)
    P = lambda d, rel: Path(d) / f"fedavg_seed{sd}" / "models" / rel  # noqa: E731
    cand = {"FedAvg+S6 baseline": P(a.base, "global.pt"), "FedAvg+S6+SC-TV (whole-map term)": P(a.sc, "global.pt"), "FedAvg+S6+SC (prediction term only)": P(a.abl, "global.pt"), "FedAvg+S6+SC-region (localised term)": P(a.region, "global.pt"),
            "FedAvg, no S6 (control)": P(a.control, "global.pt")}
    for tag, d in (("baseline", a.base), ("+SC", a.sc)):
        for c in ("S6", "S1", "S2", "S3"):
            cand[f"FedBN+S6 {tag}, client {c}"] = Path(d) / f"fedbn_seed{sd}" / "models" / f"client_{c}.pt"
    models = {k: load_model_file(p) for k, p in cand.items() if Path(p).exists()}
    missing = [k for k, p in cand.items() if not Path(p).exists()]
    print("evaluating", list(models), "| missing", missing)

    # ---------- S6 test images under the four conditions ----------
    base = build_artifact(cfg)
    conds = {"none": base.with_mode("none"), "planted": base, "flipped": base.with_mode("flipped"),
             "moved": MovedRuler(base.kind, base.sites, base.p_pos, base.p_neg, base.seed, "planted")}
    data = {c: gather(cfg, "S6", tf, sd) for c, tf in conds.items()}
    y = data["none"][1]
    assert all((data[c][1] == y).all() and data[c][3] == data["none"][3] for c in conds), "conditions must contain identical images/labels in the same order"
    S = data["none"][0].shape[-1]
    reg_pl, reg_mv = data["planted"][2], data["moved"][2]
    has_art = reg_pl.reshape(len(y), -1).any(1)
    chk = {"split_seed": sd, "n_test_images": int(len(y)), "n_malignant": int(y.sum()), "n_with_ruler": int(has_art.sum()),
           "P(ruler|malignant)": float(has_art[y == 1].mean()), "P(ruler|benign)": float(has_art[y == 0].mean()),
           "removed_condition_has_no_ruler_pixels": bool(not data["none"][2].any()),
           "moved_ruler_overlap_with_planted": float((reg_pl & reg_mv).sum() / max(reg_mv.sum(), 1)),
           "moved_only_where_planted": bool(((reg_mv.reshape(len(y), -1).any(1)) == has_art).all()),
           "labels_identical_across_conditions": True}
    P_ = {n: {c: probs(m, data[c][0]) for c in conds} for n, m in models.items()}
    M = {n: {c: maps(m, data[c][0], S) for c in ("none", "planted", "moved")} for n, m in models.items()}

    R = {"design_check": chk, "A_classification": {}, "B_artifact_sensitivity": {}, "C_explanations": {}, "D_guards": {}, "E_site_differences": {}}

    # ---------- A: classification ----------
    rows = []
    for n in models:
        per = {c: compute_metrics(y, P_[n][c]) for c in conds}
        R["A_classification"][n] = {c: {k: round(v, 4) for k, v in m.items() if k in ("auc", "sensitivity", "specificity", "balanced_accuracy", "f1", "ece")} for c, m in per.items()}
        for c, m in per.items():
            rows.append({"model": n, "condition": c, **{k: m[k] for k in ("auc", "sensitivity", "specificity", "balanced_accuracy", "f1", "ece")}})
    pd.DataFrame(rows).to_csv(out / "A_S6_metrics_by_condition.csv", index=False)

    # per-site AUC from the saved test metrics of each run (own models)
    site_rows = []
    for n, p in cand.items():
        mj = Path(p).parents[1] / "metrics.json"
        if not mj.exists() or n not in models:
            continue
        res = json.load(open(mj))
        if "FedBN" in n:
            c = n.split("client ")[1]
            tbs = res["by_client"][c]["test_by_site"]
        else:
            tbs = next(iter(res["by_client"].values()))["test_by_site"]
        site_rows.append({"model": n, **{f"AUC_{s}": round(m["auc"], 4) for s, m in tbs.items()}, **{f"ECE_{s}": round(m["ece"], 4) for s, m in tbs.items()},
                          "S1_sens": round(tbs["S1"]["sensitivity"], 3), "S1_spec": round(tbs["S1"]["specificity"], 3), "S1_balacc": round(tbs["S1"]["balanced_accuracy"], 3), "S1_f1": round(tbs["S1"]["f1"], 3)})
    pd.DataFrame(site_rows).to_csv(out / "A_per_site_test_metrics.csv", index=False)
    R["A_per_site_test_metrics"] = site_rows

    # ---------- B: artifact sensitivity ----------
    per_img = {}
    for n in models:
        pn, pp, pf, pm = (P_[n][c] for c in ("none", "planted", "flipped", "moved"))
        d = pp - pn
        per_img[n] = {"dP": d, "dP_moved": pm - pn, "flip": ((pp >= .5) != (pn >= .5)).astype(float)}
        R["B_artifact_sensitivity"][n] = {
            "dP_planted_minus_clean (images with ruler)": dict(zip(("mean", "lo", "hi"), boot_ci(d[has_art]))),
            "dP_moved_minus_clean (images with ruler)": dict(zip(("mean", "lo", "hi"), boot_ci((pm - pn)[has_art]))),
            "pred_flip_rate_ruler_removed (images with ruler)": float(per_img[n]["flip"][has_art].mean()),
            "AUC clean / planted / flipped / moved": [round(float(roc_auc_score(y, P_[n][c])), 4) for c in ("none", "planted", "flipped", "moved")],
            "AUC drop when association reversed (planted - flipped)": round(float(roc_auc_score(y, pp) - roc_auc_score(y, pf)), 4)}
    comp = {}
    for ref, other in (("FedAvg+S6 baseline", "FedAvg+S6+SC-TV (whole-map term)"), ("FedAvg+S6 baseline", "FedAvg+S6+SC (prediction term only)"), ("FedAvg+S6 baseline", "FedAvg+S6+SC-region (localised term)"), ("FedBN+S6 baseline, client S6", "FedBN+S6 +SC, client S6"), ("FedBN+S6 baseline, client S1", "FedBN+S6 +SC, client S1")):
        if ref in models and other in models:
            comp[f"{other}  minus  {ref}"] = {
                "change in mean dP(planted-clean), images with ruler": paired_boot_diff(per_img[other]["dP"][has_art], per_img[ref]["dP"][has_art], 0),
                "change in pred-flip rate (images with ruler)": float(per_img[other]["flip"][has_art].mean() - per_img[ref]["flip"][has_art].mean()),
                "change in AUC(planted)-AUC(flipped)": round(R["B_artifact_sensitivity"][other]["AUC drop when association reversed (planted - flipped)"] - R["B_artifact_sensitivity"][ref]["AUC drop when association reversed (planted - flipped)"], 4)}
    R["B_baseline_vs_SC_paired"] = comp
    R["B_note"] = "change = SC minus baseline; a negative change in dP means SC reduced the ruler-induced probability shift. Paired bootstrap over the same images (ignores lesion clustering)."

    # ---------- C: explanations on artifact-bearing images ----------
    for n in models:
        m0, mp, mm = M[n]["none"][has_art], M[n]["planted"][has_art], M[n]["moved"][has_art]
        rp, rm = reg_pl[has_art], reg_mv[has_art]
        null = ((m0.flatten(1).sum(1) == 0) | (mp.flatten(1).sum(1) == 0))
        valid = ~null
        tv_pl = tv(m0, mp)[valid].numpy()
        tv_mv = tv(m0, mm)[valid & (mm.flatten(1).sum(1) > 0)].numpy() if (valid & (mm.flatten(1).sum(1) > 0)).any() else np.array([np.nan])
        ratio = lambda m, r: np.array([(m[i] * torch.from_numpy(r[i]).float()).sum().item() / max(r[i].mean(), 1e-9) if m[i].sum() > 0 else np.nan for i in range(len(m))])  # noqa: E731
        R["C_explanations"][n] = {
            "n_images_with_ruler": int(has_art.sum()), "n_valid_pairs (non-null maps in clean and planted)": int(valid.sum()),
            "mass on ruler region / area: planted image": float(np.nanmean(ratio(mp, rp))), "same region, clean image": float(np.nanmean(ratio(m0, rp))),
            "moved image, at new position": float(np.nanmean(ratio(mm, rm))), "moved image, at old position": float(np.nanmean(ratio(mm, rp))),
            "stability TV(clean, planted) mean [lower = more stable]": float(np.mean(tv_pl)), "stability TV(clean, moved) mean": float(np.nanmean(tv_mv)),
            "stability TV(clean, planted) bootstrap": dict(zip(("mean", "lo", "hi"), boot_ci(tv_pl)))}
        mal = torch.from_numpy(y[has_art] == 1)
        vm = valid & mal
        R["C_explanations"][n]["malignant images with ruler: n / valid pairs / TV(clean, planted)"] = [int(mal.sum()), int(vm.sum()), float(tv(m0, mp)[vm].mean()) if vm.any() else float("nan")]
        R["C_explanations"][n]["malignant images with ruler: mass on ruler (planted) / (clean, same region)"] = [float(np.nanmean(ratio(mp[mal], rp[mal.numpy()]))), float(np.nanmean(ratio(m0[mal], rp[mal.numpy()])))]
        per_img[n]["tv"] = np.where(valid.numpy(), tv(m0, mp).numpy(), np.nan)
    comp = {}
    for ref, other in (("FedAvg+S6 baseline", "FedAvg+S6+SC-TV (whole-map term)"), ("FedAvg+S6 baseline", "FedAvg+S6+SC (prediction term only)"), ("FedAvg+S6 baseline", "FedAvg+S6+SC-region (localised term)")):
        if ref in models and other in models:
            comp[f"{other} minus {ref}: TV(clean,planted)"] = paired_boot_diff(per_img[other]["tv"], per_img[ref]["tv"], 0)
    R["C_baseline_vs_SC_paired_TV"] = comp

    # ---------- D: guards against degenerate maps ----------
    blob = centre_blob(S)
    S3 = SiteDataset(cfg, "S3", "test", sd, transform=artifact_transform(cfg))
    keep = [i for i in range(len(S3)) if S3.index.loc[int(S3.df.iloc[i]["cache_row"]), "has_mask"]]
    xm = torch.stack([S3[i]["image"] for i in keep]) if keep else None
    mk = np.stack([S3[i]["mask"][0].numpy() for i in keep]) > 0.5 if keep else None
    clean_all = data["none"][0]
    for n, m in models.items():
        mc = M[n]["none"]
        nonnull = mc.flatten(1).sum(1) > 0
        d = {"clean S6 images: null-map rate": float(1 - nonnull.float().mean()),
             "null-map rate, malignant images": float(1 - nonnull[torch.from_numpy(y == 1)].float().mean()),
             "null-map rate, benign images": float(1 - nonnull[torch.from_numpy(y == 0)].float().mean()),
             "normalised entropy (1 = uniform, 0 = single pixel)": float(entropy_norm(mc[nonnull]).mean()) if nonnull.any() else float("nan"),
             "peak / mean": float((mc[nonnull].flatten(1).max(1).values * S * S).mean()) if nonnull.any() else float("nan")}
        if int(nonnull.sum()) > 3:
            flat = mc[nonnull].flatten(1).numpy()
            rg = np.random.default_rng(0)
            pr = rg.integers(0, len(flat), (300, 2)); pr = pr[pr[:, 0] != pr[:, 1]]
            d["between-image map similarity (mean Spearman of maps of DIFFERENT images; ~0 = image-specific, ->1 = collapsed)"] = float(np.mean([spearmanr(flat[i], flat[j])[0] for i, j in pr]))
            fr = np.ones((S, S), bool); w_ = int(round(0.15 * S)); fr[w_:S - w_, w_:S - w_] = False
            d["border enrichment (outer 15% mass / area; 1 = uniform)"] = float((mc[nonnull][:, torch.from_numpy(fr)].sum(1) / fr.mean()).mean())
        if keep:
            ms = maps(m, xm, S)
            ok = ms.flatten(1).sum(1) > 0
            d["S3 expert-mask test images (n)"] = int(len(keep))
            d["S3 lesion mass / area (mean over non-null maps)"] = float(np.mean([(ms[i] * torch.from_numpy(mk[i]).float()).sum().item() / mk[i].mean() for i in range(len(ms)) if ok[i]])) if ok.any() else float("nan")
            d["S3 null-map rate"] = float(1 - ok.float().mean())
        R["D_guards"][n] = d
    if keep:
        R["D_guards"]["centre-blob reference (not a model)"] = {"S3 lesion mass / area": float(np.mean([(blob * torch.from_numpy(mk[i]).float()).sum().item() / mk[i].mean() for i in range(len(keep))])), "n": int(len(keep))}
    for ref, other in (("FedAvg+S6 baseline", "FedAvg+S6+SC-TV (whole-map term)"), ("FedAvg+S6 baseline", "FedAvg+S6+SC (prediction term only)"), ("FedAvg+S6 baseline", "FedAvg+S6+SC-region (localised term)"), ("FedBN+S6 baseline, client S1", "FedBN+S6 +SC, client S1")):
        if ref in models and other in models:
            a_, b_ = cams(models[ref], clean_all), cams(models[other], clean_all)
            up = lambda c: torch.nn.functional.interpolate(torch.relu(c)[:, None], size=(S, S), mode="bilinear", align_corners=False)[:, 0].flatten(1).numpy()  # noqa: E731
            ua, ub = up(a_), up(b_)
            rho = [spearmanr(ua[i], ub[i])[0] for i in range(len(ua)) if ua[i].std() > 0 and ub[i].std() > 0]
            R["D_guards"][f"agreement SC vs baseline on CLEAN images: {other}"] = {"mean Spearman": float(np.mean(rho)), "n_images": len(rho)}
    R["D_note"] = "Not-degenerate = non-null maps, entropy well below 1, lesion mass above the centre-blob reference, and clean-image maps still correlated with the baseline's. This is a screen, not proof of faithfulness."

    # ---------- E: site differences (FedBN client models, identical clean images) ----------
    cl = {c: models.get(f"FedBN+S6 {t}, client {c}") for t in ("baseline", "+SC") for c in ("S1", "S2", "S3")}
    probe = build_probe_set(cfg, sd, 20)
    probe = probe[probe["site"].isin(["S1", "S2", "S3", "S4", "S5"])]
    xs, sites = [], []
    for site, g in probe.groupby("site"):
        ds = SiteDataset(cfg, site, "test", sd, transform=None, uids=g["uid"].tolist())
        for b in make_loader(ds, 32):
            xs.append(b["image"]); sites += [site] * len(b["uid"])
    xp = torch.cat(xs)
    for tag in ("baseline", "+SC"):
        ms_ = {c: models.get(f"FedBN+S6 {tag}, client {c}") for c in ("S1", "S2", "S3")}
        if any(v is None for v in ms_.values()):
            continue
        mp_ = {c: maps(m, xp, S) for c, m in ms_.items()}
        pp_ = {c: probs(m, xp) for c, m in ms_.items()}
        pairs = [("S1", "S2"), ("S1", "S3"), ("S2", "S3")]
        div_map = {f"{p}-{q}": float(tv(mp_[p], mp_[q])[(mp_[p].flatten(1).sum(1) > 0) & (mp_[q].flatten(1).sum(1) > 0)].mean()) for p, q in pairs}
        div_pred = {f"{p}-{q}": float(np.abs(pp_[p] - pp_[q]).mean()) for p, q in pairs}
        res_mj = json.load(open(Path(a.sc if tag == "+SC" else a.base) / f"fedbn_seed{sd}" / "metrics.json"))
        adv = {c: float(res_mj["by_client"][c]["test_by_site"][c]["auc"] - np.mean([res_mj["by_client"][c]["test_by_site"][o]["auc"] for o in ("S1", "S2", "S3") if o != c])) for c in ("S1", "S2", "S3")}
        R["E_site_differences"][f"FedBN+S6 {tag}"] = {"n_common_clean_images": int(len(xp)), "mean TV between clients' maps (higher = more site-specific explanations)": div_map,
                                                       "mean |dP| between clients' predictions": div_pred, "own-site AUC advantage (own AUC minus mean of other S1-S3 sites)": adv}
    R["E_note"] = "If SC erased site differences, between-client divergences and own-site advantages would collapse; unchanged values mean they were preserved (SC only compares an image with its own variant, never sites with each other)."

    json.dump(R, open(out / "results.json", "w"), indent=2, default=str)
    flat = []
    for n in models:
        r, b = R["B_artifact_sensitivity"][n], R["C_explanations"][n]
        flat.append({"model": n, "dP_ruler_added": r["dP_planted_minus_clean (images with ruler)"]["mean"], "dP_lo": r["dP_planted_minus_clean (images with ruler)"]["lo"], "dP_hi": r["dP_planted_minus_clean (images with ruler)"]["hi"],
                     "flip_rate": r["pred_flip_rate_ruler_removed (images with ruler)"], "AUC_planted_minus_flipped": r["AUC drop when association reversed (planted - flipped)"],
                     "AUC_clean": r["AUC clean / planted / flipped / moved"][0], "AUC_planted": r["AUC clean / planted / flipped / moved"][1],
                     "mass_on_ruler_planted": b["mass on ruler region / area: planted image"], "mass_same_region_clean": b["same region, clean image"],
                     "TV_clean_vs_planted": b["stability TV(clean, planted) mean [lower = more stable]"], "null_rate_clean": R["D_guards"][n]["clean S6 images: null-map rate"],
                     "entropy": R["D_guards"][n]["normalised entropy (1 = uniform, 0 = single pixel)"],
                     "between_image_similarity": R["D_guards"][n].get("between-image map similarity (mean Spearman of maps of DIFFERENT images; ~0 = image-specific, ->1 = collapsed)"),
                     "border_enrichment": R["D_guards"][n].get("border enrichment (outer 15% mass / area; 1 = uniform)"), "S3_lesion_mass": R["D_guards"][n].get("S3 lesion mass / area (mean over non-null maps)")})
    df = pd.DataFrame(flat)
    df.to_csv(out / "summary_table.csv", index=False)
    nl = chr(10)
    md = ["# Baseline vs selective consistency (generated by scripts/evaluate_consistency.py)", "", f"Split seed {sd}; S6 test images (SYNTHETIC ruler in simulated site S6); one training seed per row; CIs and tests are in results.json.", "",
          "## Design checks", "", "```", json.dumps(chk, indent=1), "```", "", "## Summary (one row per model)", "", "```", df.round(3).to_string(index=False), "```", "",
          "## Baseline vs SC (paired, SC minus baseline)", "", "```", json.dumps({"prediction": R["B_baseline_vs_SC_paired"], "explanation TV": R["C_baseline_vs_SC_paired_TV"]}, indent=1, default=str), "```", "",
          "Guards: " + R["D_note"], "", "Site differences: " + R["E_note"]]
    (out / "results.md").write_text(nl.join(md), encoding="utf-8")
    print(df.round(3).to_string(index=False))
    print(json.dumps({"design_check": chk, "paired": R["B_baseline_vs_SC_paired"], "tv_paired": R["C_baseline_vs_SC_paired_TV"], "E": R["E_site_differences"]}, indent=1, default=str)[:5000])


if __name__ == "__main__":
    main()
