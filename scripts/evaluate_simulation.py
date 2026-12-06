"""STUDY 2 evaluation of BOTH objectives for single global FedAvg models, on identical test images, one split seed at a time.

    python scripts/evaluate_simulation.py --seed 0 --out results_v2/eval/seed0

OBJECTIVE 1 - suppress spurious divergence (S6 test images; conditions clean / planted / reversed / moved)
  dP = change of P(malignant) when the ruler is added (images that carry one), flips, AUC per condition, Grad-CAM and Integrated-Gradients mass at the ruler,
  CLOSURE = share of the baseline's excess ruler effect that an arm removes:  (dP_baseline - dP_arm) / (dP_baseline - dP_control), control = FedAvg without the S6 client.
OBJECTIVE 2 - preserve legitimate site divergence (clean test images of S1..S5; S4/S5 are SIMULATED shifts)
  per-site AUC / sensitivity / specificity / balanced accuracy / F1 / ECE and paired AUC differences (arm vs baseline, arm vs control);
  PRIOR TRACKING: does mean predicted P(malignant) still follow each site's true malignant prevalence (correlation, mean abs. error)?
  BETWEEN-SITE DIVERGENCE: distances between sites of mean prediction and of the site-average Grad-CAM map - collapse of these distances = site structure erased.
EXPLANATION GUARDS: null-map rate, normalised entropy, between-image map similarity, border enrichment, lesion mass vs centre blob (S3 masks), agreement with the baseline's
  clean maps; the same similarity/border/ruler-mass checks for Integrated Gradients with a BLURRED baseline (the black baseline cannot see a dark ruler).
Nothing here establishes faithfulness or clinical meaning; labels and sites are dataset-derived, S4-S6 are simulated."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from analyze_s2_drop import paired_auc_ci
from artifact_experiment import boot_ci, gather, probs
from evaluate_consistency import cams, centre_blob, entropy_norm, maps, tv
from sfx.data.artifacts import MovedRuler, build_artifact
from sfx.data.dataset import SiteDataset, make_loader
from sfx.metrics.prediction import compute_metrics
from sfx.train.consistency import cam_to_map
from sfx.train.evaluation import artifact_transform
from sfx.train.registry import load_model_file
from sfx.utils.config import load_config

SITES = ("S1", "S2", "S3", "S4", "S5")
ARMS = {  # name -> run folder template ({sd} = split seed)
    "baseline (FedAvg+S6)": "results_v1/runs_s6client/fedavg_seed{sd}",
    "control (no S6 client)": None,   # resolved below (seed 0: results_v1/runs, else results_v2/runs_control)
    "pred-only SC": "results_v1/runs_s6client_sc_predonly/fedavg_seed{sd}",
    "SC-BN (BN-safe pred SC)": "results_v2/runs_sc_bn/fedavg_seed{sd}",
    "AUG (decorrelating aug.)": "results_v2/runs_aug/fedavg_seed{sd}",
    "AUG+SC-BN": "results_v2/runs_aug_sc_bn/fedavg_seed{sd}",
    "localised-expl. SC": "results_v1/runs_s6client_sc_region/fedavg_seed{sd}",
    "whole-map-expl. SC": "results_v1/runs_s6client_sc/fedavg_seed{sd}",
}
NOISE = {"baseline, training seed 10": "results_v2/runs_noise_t10/fedavg_seed{sd}", "baseline, training seed 11": "results_v2/runs_noise_t11/fedavg_seed{sd}"}


def arm_paths(sd):
    out = {}
    for n, t in ARMS.items():
        if t is None:
            t = "results_v1/runs/fedavg_seed0" if sd == 0 else f"results_v2/runs_control/fedavg_seed{sd}"
        p = Path(t.format(sd=sd)) / "models" / "global.pt"
        if p.exists():
            out[n] = p
    for n, t in NOISE.items():
        p = Path(t.format(sd=sd)) / "models" / "global.pt"
        if p.exists():
            out[n] = p
    return out


@torch.no_grad()
def _p(model, x):
    return probs(model, x)


def ig_blur(model, x, steps=16, sigma=8.0):
    """Integrated Gradients (malignant score) with a heavily BLURRED copy of the image as baseline. -> (B,S,S) maps summing to 1 (0 if all-zero)."""
    model.eval()
    base = TF.gaussian_blur(x, kernel_size=[41, 41], sigma=[sigma, sigma])
    delta = (x - base).detach()
    tot = torch.zeros_like(x)
    for k in range(steps):
        xi = (base + (k + 0.5) / steps * delta).detach().clone().requires_grad_(True)
        g = torch.autograd.grad(model(xi, None)[:, 1].sum(), xi)[0]
        tot += g.detach()
    a = (delta * tot / steps).abs().sum(1)
    return a / a.flatten(1).sum(1).clamp_min(1e-12)[:, None, None]


def mass_ratio(m, region):
    reg = torch.from_numpy(region).float()
    area = reg.flatten(1).mean(1).clamp_min(1e-9)
    ok = m.flatten(1).sum(1) > 0
    r = (m * reg).flatten(1).sum(1) / area
    return np.where(ok.numpy(), r.numpy(), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v1_cpu.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--n-ig", type=int, default=96)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = load_config(a.config)
    sd = a.seed
    out = Path(a.out or f"results_v2/eval/seed{sd}")
    out.mkdir(parents=True, exist_ok=True)
    paths = arm_paths(sd)
    models = {n: load_model_file(p) for n, p in paths.items()}
    print("arms:", list(models))
    BASE, CTRL = "baseline (FedAvg+S6)", "control (no S6 client)"

    # ---------------- S6 test images, four conditions ----------------
    b0 = build_artifact(cfg)
    conds = {"none": b0.with_mode("none"), "planted": b0, "flipped": b0.with_mode("flipped"), "moved": MovedRuler(b0.kind, b0.sites, b0.p_pos, b0.p_neg, b0.seed, "planted")}
    D = {c: gather(cfg, "S6", tf, sd) for c, tf in conds.items()}
    y = D["none"][1]
    assert all((D[c][1] == y).all() and D[c][3] == D["none"][3] for c in conds)
    S = D["none"][0].shape[-1]
    reg_pl, reg_mv = D["planted"][2], D["moved"][2]
    has = reg_pl.reshape(len(y), -1).any(1)
    design = {"split_seed": sd, "n_test": int(len(y)), "n_malignant": int(y.sum()), "n_with_ruler": int(has.sum()), "P(ruler|malignant)": float(has[y == 1].mean()), "P(ruler|benign)": float(has[y == 0].mean()),
              "clean_has_no_ruler_pixels": bool(not D["none"][2].any()), "moved_overlap_with_planted": float((reg_pl & reg_mv).sum() / max(reg_mv.sum(), 1))}
    P = {n: {c: _p(m, D[c][0]) for c in conds} for n, m in models.items()}
    dP = {n: (P[n]["planted"] - P[n]["none"]) for n in models}

    R = {"design": design, "arms": list(models), "objective1": {}, "objective2": {}, "guards": {}, "noise_floor": {}}
    rng = np.random.default_rng(0)

    # ---------------- Objective 1 ----------------
    for n in models:
        pn, pp, pf, pm = (P[n][c] for c in ("none", "planted", "flipped", "moved"))
        o = {"dP_ruler_added": dict(zip(("mean", "lo", "hi"), boot_ci(dP[n][has]))), "dP_moved": float((pm - pn)[has].mean()),
             "flip_rate_ruler_removed": float(((pp >= .5) != (pn >= .5))[has].mean()),
             "AUC": {c: float(roc_auc_score(y, P[n][c])) for c in conds}, "AUC_planted_minus_reversed": float(roc_auc_score(y, pp) - roc_auc_score(y, pf))}
        if BASE in models and CTRL in models and n not in (BASE, CTRL):
            idx = np.where(has)[0]
            def closure(i):
                num = dP[BASE][i].mean() - dP[n][i].mean()
                den = dP[BASE][i].mean() - dP[CTRL][i].mean()
                return num / den
            cl = [closure(idx[rng.integers(0, len(idx), len(idx))]) for _ in range(1000)]
            o["closure_of_baseline_excess"] = {"point": float(closure(idx)), "lo": float(np.quantile(cl, .025)), "hi": float(np.quantile(cl, .975))}
            d = dP[n][has] - dP[BASE][has]
            o["dP_change_vs_baseline"] = dict(zip(("mean", "lo", "hi"), boot_ci(d)))
        R["objective1"][n] = o

    # ---------------- Objective 2: per-site clean test sets ----------------
    SD, SY = {}, {}
    for s in SITES:
        ds = SiteDataset(cfg, s, "test", sd, transform=artifact_transform(cfg))
        xs, ys = [], []
        for b in make_loader(ds, 64):
            xs.append(b["image"]); ys.append(b["label"])
        SD[s], SY[s] = torch.cat(xs), torch.cat(ys).numpy()
    SP = {n: {s: _p(m, SD[s]) for s in SITES} for n, m in models.items()}
    prev = {s: float(SY[s].mean()) for s in SITES}
    R["site_prevalence"] = prev
    R["site_n"] = {s: int(len(SY[s])) for s in SITES}
    site_rows = []
    for n in models:
        o2 = {"sites": {}}
        for s in SITES:
            m = compute_metrics(SY[s], SP[n][s])
            o2["sites"][s] = {k: m[k] for k in ("auc", "sensitivity", "specificity", "balanced_accuracy", "f1", "ece")}
            o2["sites"][s]["mean_P_malignant"] = float(SP[n][s].mean())
            for ref in (BASE, CTRL):
                if ref in models and n != ref:
                    d, lo, hi = paired_auc_ci(SY[s], SP[n][s], SP[ref][s])
                    o2["sites"][s][f"dAUC_vs_{'baseline' if ref == BASE else 'control'}"] = [d, lo, hi]
            site_rows.append({"arm": n, "site": s, **{k: v for k, v in o2["sites"][s].items() if not isinstance(v, list)},
                              **{k: v[0] for k, v in o2["sites"][s].items() if isinstance(v, list)}, **{k + "_lo": v[1] for k, v in o2["sites"][s].items() if isinstance(v, list)}, **{k + "_hi": v[2] for k, v in o2["sites"][s].items() if isinstance(v, list)}})
        mp = np.array([o2["sites"][s]["mean_P_malignant"] for s in SITES]); pv = np.array([prev[s] for s in SITES])
        o2["prior_tracking"] = {"corr_meanP_vs_prevalence (5 sites)": float(np.corrcoef(mp, pv)[0, 1]), "mean_abs_gap_meanP_vs_prevalence": float(np.abs(mp - pv).mean())}
        pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
        o2["between_site_divergence"] = {"mean |diff of mean prediction| over site pairs": float(np.mean([abs(mp[i] - mp[j]) for i, j in pairs]))}
        o2["site_AUC_spread"] = float(np.std([o2["sites"][s]["auc"] for s in SITES]))
        R["objective2"][n] = o2
    pd.DataFrame(site_rows).to_csv(out / "objective2_sites.csv", index=False)

    # site-average Grad-CAM maps and their distances (explanation divergence between sites)
    smap = {}
    for n, m in models.items():
        sm = {s: maps(m, SD[s], S) for s in SITES}
        mean_map = {s: (sm[s][sm[s].flatten(1).sum(1) > 0].mean(0) if (sm[s].flatten(1).sum(1) > 0).any() else torch.zeros(S, S)) for s in SITES}
        smap[n] = sm
        d = [float(0.5 * (mean_map[SITES[i]] - mean_map[SITES[j]]).abs().sum()) for i in range(5) for j in range(i + 1, 5)]
        R["objective2"][n]["between_site_divergence"]["mean TV between site-average Grad-CAM maps"] = float(np.mean(d))

    # ---------------- explanation guards ----------------
    blob = centre_blob(S)
    S3 = SiteDataset(cfg, "S3", "test", sd, transform=artifact_transform(cfg))
    keep = [i for i in range(len(S3)) if S3.index.loc[int(S3.df.iloc[i]["cache_row"]), "has_mask"]]
    xm = torch.stack([S3[i]["image"] for i in keep]) if keep else None
    mk = np.stack([S3[i]["mask"][0].numpy() for i in keep]) > 0.5 if keep else None
    fr = np.ones((S, S), bool); w_ = int(round(0.15 * S)); fr[w_:S - w_, w_:S - w_] = False
    frt = torch.from_numpy(fr)
    # subset for IG: stratified, with ruler
    sub = np.concatenate([np.where(has & (y == l))[0][:a.n_ig // 2] for l in (0, 1)])
    base_clean_cam = cams(models[BASE], D["none"][0]) if BASE in models else None
    for n, m in models.items():
        mc = maps(m, D["none"][0], S)
        ok = mc.flatten(1).sum(1) > 0
        g = {"null_rate_all": float(1 - ok.float().mean()), "null_rate_malignant": float(1 - ok[torch.from_numpy(y == 1)].float().mean()), "null_rate_benign": float(1 - ok[torch.from_numpy(y == 0)].float().mean())}
        if int(ok.sum()) > 3:
            flat = mc[ok].flatten(1).numpy()
            pr = rng.integers(0, len(flat), (300, 2)); pr = pr[pr[:, 0] != pr[:, 1]]
            g["between_image_similarity"] = float(np.mean([spearmanr(flat[i], flat[j])[0] for i, j in pr]))
            g["border_enrichment"] = float((mc[ok][:, frt].sum(1) / fr.mean()).mean())
            g["entropy"] = float(entropy_norm(mc[ok]).mean())
        if keep:
            ms = maps(m, xm, S); okm = ms.flatten(1).sum(1) > 0
            g["S3_lesion_mass_over_area"] = float(np.mean([(ms[i] * torch.from_numpy(mk[i]).float()).sum().item() / mk[i].mean() for i in range(len(ms)) if okm[i]])) if okm.any() else float("nan")
        if BASE in models and n != BASE:
            ua = torch.relu(base_clean_cam)[:, None]; ub = torch.relu(cams(m, D["none"][0]))[:, None]
            up = lambda c: torch.nn.functional.interpolate(c, size=(S, S), mode="bilinear", align_corners=False)[:, 0].flatten(1).numpy()  # noqa: E731
            fa, fb = up(ua), up(ub)
            rho = [spearmanr(fa[i], fb[i])[0] for i in range(len(fa)) if fa[i].std() > 0 and fb[i].std() > 0]
            g["agreement_with_baseline_clean_maps"] = float(np.mean(rho))
        # Grad-CAM mass at the ruler
        mp_ = maps(m, D["planted"][0], S)
        g["gradcam_ruler_mass_over_area_planted"] = float(np.nanmean(mass_ratio(mp_[has], reg_pl[has])))
        g["gradcam_ruler_mass_over_area_clean_same_region"] = float(np.nanmean(mass_ratio(mc[has], reg_pl[has])))
        # IG with blurred baseline on the subset
        igp = torch.cat([ig_blur(m, D["planted"][0][sub][i:i + 16]) for i in range(0, len(sub), 16)])
        igc = torch.cat([ig_blur(m, D["none"][0][sub][i:i + 16]) for i in range(0, len(sub), 16)])
        g["IGblur_ruler_mass_over_area_planted"] = float(np.nanmean(mass_ratio(igp, reg_pl[sub])))
        g["IGblur_ruler_mass_over_area_clean_same_region"] = float(np.nanmean(mass_ratio(igc, reg_pl[sub])))
        flat = igc.flatten(1).numpy()
        pr = rng.integers(0, len(flat), (200, 2)); pr = pr[pr[:, 0] != pr[:, 1]]
        g["IGblur_between_image_similarity"] = float(np.mean([spearmanr(flat[i], flat[j])[0] for i, j in pr]))
        g["IGblur_border_enrichment"] = float((igc[:, frt].sum(1) / fr.mean()).mean())
        R["guards"][n] = g
    if keep:
        R["guards"]["centre-blob reference"] = {"S3_lesion_mass_over_area": float(np.mean([(blob * torch.from_numpy(mk[i]).float()).sum().item() / mk[i].mean() for i in range(len(keep))])), "n": int(len(keep))}

    # ---------------- noise floor: baseline replicates differing only in the training seed ----------------
    reps = [n for n in models if n == BASE or n.startswith("baseline, training seed")]
    if len(reps) >= 2:
        for s in SITES:
            v = [R["objective2"][n]["sites"][s]["auc"] for n in reps]
            R["noise_floor"][s] = {"AUCs": [round(x, 4) for x in v], "range": float(max(v) - min(v)), "sd": float(np.std(v, ddof=1))}
        R["noise_floor"]["dP_ruler_added"] = {"values": [round(R["objective1"][n]["dP_ruler_added"]["mean"], 4) for n in reps]}

    json.dump(R, open(out / "results.json", "w"), indent=2, default=str)
    rows = []
    for n in models:
        o1, o2, g = R["objective1"][n], R["objective2"][n], R["guards"][n]
        rows.append({"arm": n, "dP": o1["dP_ruler_added"]["mean"], "dP_lo": o1["dP_ruler_added"]["lo"], "dP_hi": o1["dP_ruler_added"]["hi"], "closure": (o1.get("closure_of_baseline_excess") or {}).get("point"),
                     "flip": o1["flip_rate_ruler_removed"], "AUC_clean": o1["AUC"]["none"], "AUC_planted": o1["AUC"]["planted"], "AUC_reversed": o1["AUC"]["flipped"], "AUC_moved": o1["AUC"]["moved"],
                     **{f"AUC_{s}": o2["sites"][s]["auc"] for s in SITES}, "prior_corr": o2["prior_tracking"]["corr_meanP_vs_prevalence (5 sites)"], "site_AUC_spread": o2["site_AUC_spread"],
                     "between_site_dP": o2["between_site_divergence"]["mean |diff of mean prediction| over site pairs"], "between_site_map_TV": o2["between_site_divergence"]["mean TV between site-average Grad-CAM maps"],
                     "null_rate": g["null_rate_all"], "between_img_sim": g.get("between_image_similarity"), "border": g.get("border_enrichment"), "S3_lesion_mass": g.get("S3_lesion_mass_over_area"),
                     "agree_base": g.get("agreement_with_baseline_clean_maps"), "GC_ruler_mass": g["gradcam_ruler_mass_over_area_planted"], "IGblur_ruler_mass": g["IGblur_ruler_mass_over_area_planted"],
                     "IGblur_between_img_sim": g["IGblur_between_image_similarity"]})
    df = pd.DataFrame(rows)
    df.to_csv(out / "summary_table.csv", index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 50)
    print(json.dumps(design))
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
