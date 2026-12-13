"""STUDY 3 evaluation: personalized FL (FedPer / FedBN), baseline vs +AUG (artifact-decorrelating augmentation), per site, on IDENTICAL test images.

    python scripts/evaluate_perfl.py --seeds 0,1 --out results_v3/eval

Models (client models of the S6-client runs, split seed = training seed):  baseline = results_v1/runs_s6client (seed 0) / results_v3/runs_perfl_base (seed 1),
AUG = results_v3/runs_perfl_aug, reference "no S6 client" = results_v1/runs (seed 0 only; never saw the ruler).
Per model and site S1-S3 (the site's OWN personalized model):
  clean metrics (AUC, accuracy, balanced acc., sensitivity, specificity, precision, F1, ECE);  metrics with the synthetic ruler on EVERY test image;
  signed / absolute change of P(malignant), by true class, flip rate, AUC change, paired bootstrap CIs over images;
  Grad-CAM (predicted class, layer4): mass in the ruler region / area on ruler images (and the same region on clean images), null-map rate, between-image map similarity.
S6 (client_S6 model, planted association P(ruler|malignant)=0.8 / P(ruler|benign)=0.2): AUC clean / planted / reversed / moved, ruler effect on images that carry a ruler.
Site specificity: AUC of every client model on every site's clean test set (own-site advantage), between-client differences of predictions and maps on identical images.
Selection analysis: FedPer vs FedBN from VALIDATION histories only (+ paired test comparison for reporting). Descriptive; CIs ignore lesion clustering and training-seed variance."""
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

from analyze_s2_drop import paired_auc_ci
from artifact_experiment import boot_ci, gather, probs
from sfx.data.artifacts import MovedRuler, PlantedArtifact, build_artifact
from sfx.metrics.prediction import compute_metrics
from sfx.train.registry import load_model_file
from sfx.utils.config import load_config
from sfx.xai.gradcam import grad_cam

SITES = ("S1", "S2", "S3")
KEYS = ("auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "ece")
MARGIN = 0.03


def run_dir(fam, variant, sd):
    if variant == "baseline":
        if fam == "ditto":
            return Path("results_v3/runs_perfl_base") / f"{fam}_seed{sd}"
        return Path("results_v1/runs_s6client" if sd == 0 else "results_v3/runs_perfl_base") / f"{fam}_seed{sd}"
    if variant == "aug":
        return Path("results_v3/runs_perfl_aug") / f"{fam}_seed{sd}"
    if variant == "noS6":
        return Path("results_v1/runs") / f"{fam}_seed{sd}"


def mets(y, p):
    m = compute_metrics(y, p)
    return {k: float(m[k]) for k in KEYS}


def gc_maps(model, x, bs=32):
    return torch.cat([grad_cam(model, x[i:i + bs], None, "pred") for i in range(0, len(x), bs)]).numpy()


def mass(h, reg):
    tot = h.reshape(len(h), -1).sum(1)
    r = np.array([(h[i][reg[i]].sum() / tot[i]) / reg[i].mean() if tot[i] > 0 and reg[i].any() else np.nan for i in range(len(h))])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v1_cpu.yaml")
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--out", default="results_v3/eval")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--n-gc", type=int, default=60, help="images per site for Grad-CAM diagnostics")
    ap.add_argument("--max-images", type=int, default=0, help="dry-run: limit test images per site")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cfg = load_config(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = build_artifact(cfg)
    rng = np.random.default_rng(0)
    R = {"seeds": {}, "note": "single split seed per entry; CIs are paired bootstrap over test images (ignore lesion clustering)"}
    for sd in [int(s) for s in a.seeds.split(",")]:
        cut = (lambda t: t[:a.max_images]) if a.max_images else (lambda t: t)
        # ---- identical test data for all models of this split seed ----
        D = {}
        for s in SITES:
            forced = PlantedArtifact(base.kind, [s], 1.0, 1.0, base.seed, "planted")          # ruler on EVERY image of this site
            xc, y, _, uids = gather(cfg, s, base.with_mode("none"), sd)
            xr, y2, reg, uids2 = gather(cfg, s, forced, sd)
            assert (y == y2).all() and uids == uids2 and reg.reshape(len(y), -1).any(1).all() and not _none(cfg, s, sd)
            D[s] = {"xc": xc, "xr": xr, "y": y, "reg": reg}
        s6 = {c: gather(cfg, "S6", tf, sd) for c, tf in {"none": base.with_mode("none"), "planted": base, "flipped": base.with_mode("flipped"),
                                                         "moved": MovedRuler(base.kind, base.sites, base.p_pos, base.p_neg, base.seed, "planted")}.items()}
        y6 = s6["none"][1]
        has6 = s6["planted"][2].reshape(len(y6), -1).any(1)
        common = {s: D[s]["xc"][:40] for s in SITES}
        xcommon = torch.cat([common[s] for s in SITES])
        res = {"design": {"split_seed": sd, "n_test": {s: int(len(D[s]["y"])) for s in SITES}, "n_malignant": {s: int(D[s]["y"].sum()) for s in SITES},
                          "S6": {"n": int(len(y6)), "n_with_ruler": int(has6.sum()), "P(ruler|mal)": float(has6[y6 == 1].mean()), "P(ruler|ben)": float(has6[y6 == 0].mean())},
                          "ruler_on_every_image_for_S1_S3": True}, "models": {}}
        P = {}
        for fam in ("fedper", "fedbn", "ditto"):
            for var in ("baseline", "aug", "noS6"):
                rd = run_dir(fam, var, sd)
                if not (rd / "models" / "client_S1.pt").exists():
                    continue
                key = f"{fam}|{var}"
                clients = {c: load_model_file(rd / "models" / f"client_{c}.pt") for c in SITES}
                e = {"run_dir": str(rd), "sites": {}, "cross_site_auc": {}}
                P[key] = {}
                for s in SITES:
                    m, d = clients[s], D[s]
                    pc, pr = probs(m, d["xc"]), probs(m, d["xr"])
                    P[key][s] = (pc, pr)
                    dp = pr - pc
                    y = d["y"]
                    sg = a.n_gc
                    xs_c, xs_r, rg = d["xc"][:sg], d["xr"][:sg], d["reg"][:sg]
                    hc, hr = gc_maps(m, xs_c), gc_maps(m, xs_r)
                    ok = hc.reshape(len(hc), -1).sum(1) > 0
                    flat = hc[ok].reshape(ok.sum(), -1)
                    pr_ = rng.integers(0, max(len(flat), 1), (200, 2)); pr_ = pr_[pr_[:, 0] != pr_[:, 1]] if len(flat) > 3 else np.zeros((0, 2), int)
                    e["sites"][s] = {"clean": mets(y, pc), "ruler": mets(y, pr), "dP_signed": dict(zip(("mean", "lo", "hi"), boot_ci(dp))), "dP_abs": float(np.abs(dp).mean()),
                                     "dP_signed_malignant_class": float(dp[y == 1].mean()), "dP_signed_benign_class": float(dp[y == 0].mean()),
                                     "flip_rate": float(((pr >= .5) != (pc >= .5)).mean()), "auc_change_ruler_minus_clean": float(roc_auc_score(y, pr) - roc_auc_score(y, pc)),
                                     "gradcam": {"n": int(len(hc)), "ruler_mass_over_area_ruler_image": float(np.nanmean(mass(hr, rg))), "same_region_clean_image": float(np.nanmean(mass(hc, rg))),
                                                 "null_rate_clean": float(1 - ok.mean()), "null_rate_ruler": float((hr.reshape(len(hr), -1).sum(1) == 0).mean()),
                                                 "between_image_similarity": float(np.mean([spearmanr(flat[i], flat[j])[0] for i, j in pr_])) if len(pr_) else None}}
                    e["cross_site_auc"][s] = {t: float(roc_auc_score(D[t]["y"], probs(m, D[t]["xc"]))) for t in SITES}
                own = np.mean([e["cross_site_auc"][s][s] for s in SITES]); off = np.mean([e["cross_site_auc"][s][t] for s in SITES for t in SITES if t != s])
                pp = {s: probs(clients[s], xcommon) for s in SITES}
                mp = {s: gc_maps(clients[s], xcommon) for s in SITES}
                def tvd(i, j):
                    a_, b_ = mp[i].reshape(len(xcommon), -1), mp[j].reshape(len(xcommon), -1)
                    ok = (a_.sum(1) > 0) & (b_.sum(1) > 0)
                    return float(0.5 * np.abs(a_[ok] / a_[ok].sum(1, keepdims=True) - b_[ok] / b_[ok].sum(1, keepdims=True)).sum(1).mean()) if ok.any() else None
                prs = [("S1", "S2"), ("S1", "S3"), ("S2", "S3")]
                e["site_specificity"] = {"own_site_auc_mean": float(own), "other_site_auc_mean": float(off), "own_site_advantage": float(own - off),
                                         "between_client_mean_abs_dP_identical_images": float(np.mean([np.abs(pp[i] - pp[j]).mean() for i, j in prs])),
                                         "between_client_map_TV_identical_images": [tvd(i, j) for i, j in prs]}
                # S6 client: planted association
                m6 = load_model_file(rd / "models" / "client_S6.pt") if (rd / "models" / "client_S6.pt").exists() else None
                if m6 is not None:
                    p6 = {c: probs(m6, s6[c][0]) for c in s6}
                    d6 = p6["planted"] - p6["none"]
                    e["S6"] = {"AUC": {c: float(roc_auc_score(y6, p6[c])) for c in s6}, "ruler_effect_images_with_ruler": dict(zip(("mean", "lo", "hi"), boot_ci(d6[has6]))),
                               "flip_rate_ruler_removed": float(((p6["planted"] >= .5) != (p6["none"] >= .5))[has6].mean()), "AUC_planted_minus_reversed": float(roc_auc_score(y6, p6["planted"]) - roc_auc_score(y6, p6["flipped"]))}
                    P[key]["S6"] = p6
                res["models"][key] = e
                print(sd, key, {s: round(e["sites"][s]["dP_signed"]["mean"], 3) for s in SITES}, flush=True)
        # ---- paired comparisons on identical test images ----
        res["paired"] = {}
        rng2 = np.random.default_rng(1)
        for fam in ("fedper", "fedbn", "ditto"):
            kb, ka = f"{fam}|baseline", f"{fam}|aug"
            if kb in P and ka in P:
                r = {}
                for s in SITES:
                    y = D[s]["y"]
                    dpb, dpa = P[kb][s][1] - P[kb][s][0], P[ka][s][1] - P[ka][s][0]
                    idx = [rng2.integers(0, len(y), len(y)) for _ in range(1000)]
                    ch = [dpa[i].mean() - dpb[i].mean() for i in idx]
                    ach = [np.abs(dpa[i]).mean() - np.abs(dpb[i]).mean() for i in idx]
                    r[s] = {"dAUC_clean_aug_minus_base": list(paired_auc_ci(y, P[ka][s][0], P[kb][s][0])), "dAUC_ruler_aug_minus_base": list(paired_auc_ci(y, P[ka][s][1], P[kb][s][1])),
                            "d_mean_signed_dP_aug_minus_base": [float(dpa.mean() - dpb.mean()), float(np.quantile(ch, .025)), float(np.quantile(ch, .975))],
                            "d_mean_abs_dP_aug_minus_base": [float(np.abs(dpa).mean() - np.abs(dpb).mean()), float(np.quantile(ach, .025)), float(np.quantile(ach, .975))]}
                if "S6" in P[kb] and "S6" in P[ka]:
                    db, da = (P[kb]["S6"]["planted"] - P[kb]["S6"]["none"])[has6], (P[ka]["S6"]["planted"] - P[ka]["S6"]["none"])[has6]
                    ch = [da[i].mean() - db[i].mean() for i in (rng2.integers(0, len(da), len(da)) for _ in range(1000))]
                    r["S6"] = {"d_ruler_effect_aug_minus_base": [float(da.mean() - db.mean()), float(np.quantile(ch, .025)), float(np.quantile(ch, .975))]}
                res["paired"][fam] = r
        res["paired_fedbn_minus_fedper_baseline_test_AUC"] = {}
        if "fedper|baseline" in P and "fedbn|baseline" in P:
            for s in SITES:
                res["paired_fedbn_minus_fedper_baseline_test_AUC"][s] = list(paired_auc_ci(D[s]["y"], P["fedbn|baseline"][s][0], P["fedper|baseline"][s][0]))
        R["seeds"][sd] = res
    # ---- selection analysis: validation only ----
    sel = {"rule": f"FedBN (or FedPer) is declared better only if the mean-over-seeds validation gap (mean of S1-S3 validation AUC at the run's selected round) is >= {MARGIN} AND has the same sign in every seed; otherwise inconclusive. Test results are never used.", "rows": []}
    for var, tag in (("noS6", "3-client (no S6)"), ("baseline", "with S6 client")):
        for sd in [int(s) for s in a.seeds.split(",")]:
            row = {"setting": tag, "split_seed": sd}
            for fam in ("fedper", "fedbn"):
                p = run_dir(fam, var, sd) / "history.csv"
                if p.exists():
                    h = pd.read_csv(p)
                    mj = json.load(open(run_dir(fam, var, sd) / "metrics.json"))
                    r = h[h["round"] == int(mj["best_round"])].iloc[0]
                    row[fam] = {"val_S1_S3_mean_at_selected_round": float(np.mean([r[f"val_auc_S{k}"] for k in (1, 2, 3)])), "selected_round": int(mj["best_round"]),
                                "per_site": {s: float(r[f"val_auc_{s}"]) for s in SITES}, "max_over_rounds_S1_S3_mean": float(max(np.mean([x[f"val_auc_S{k}"] for k in (1, 2, 3)]) for _, x in h.iterrows()))}
            if "fedper" in row and "fedbn" in row:
                row["gap_fedbn_minus_fedper"] = row["fedbn"]["val_S1_S3_mean_at_selected_round"] - row["fedper"]["val_S1_S3_mean_at_selected_round"]
                sel["rows"].append(row)
    s6rows = [r for r in sel["rows"] if r["setting"] == "with S6 client"]
    gaps = [r["gap_fedbn_minus_fedper"] for r in s6rows]
    allgaps = [r["gap_fedbn_minus_fedper"] for r in sel["rows"]]
    sel["mean_gap_with_S6_runs"] = float(np.mean(gaps)) if gaps else None
    sel["gaps_all_runs"] = allgaps
    sel["same_sign_all_runs"] = bool(len(allgaps) > 0 and (all(g > 0 for g in allgaps) or all(g < 0 for g in allgaps)))
    sel["verdict"] = ("fedbn" if (sel["mean_gap_with_S6_runs"] or 0) >= MARGIN and sel["same_sign_all_runs"] else "fedper" if (sel["mean_gap_with_S6_runs"] or 0) <= -MARGIN and sel["same_sign_all_runs"] else "inconclusive")
    R["selection"] = sel
    json.dump(R, open(out / "perfl_results.json", "w"), indent=2)
    rows = []
    for sd, res in R["seeds"].items():
        for key, e in res["models"].items():
            for s in SITES:
                t = e["sites"][s]
                rows.append({"split_seed": sd, "model": key, "site": s, **{f"clean_{k}": t["clean"][k] for k in KEYS}, **{f"ruler_{k}": t["ruler"][k] for k in ("auc", "balanced_accuracy", "sensitivity", "specificity", "f1")},
                             "dP_signed": t["dP_signed"]["mean"], "dP_lo": t["dP_signed"]["lo"], "dP_hi": t["dP_signed"]["hi"], "dP_abs": t["dP_abs"], "flip": t["flip_rate"],
                             "ruler_mass": t["gradcam"]["ruler_mass_over_area_ruler_image"], "null_clean": t["gradcam"]["null_rate_clean"], "map_sim": t["gradcam"]["between_image_similarity"]})
    pd.DataFrame(rows).to_csv(out / "perfl_summary.csv", index=False)
    print(json.dumps({"selection_verdict": sel["verdict"], "gaps": allgaps, "mean_gap_S6": sel["mean_gap_with_S6_runs"]}))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows)[["split_seed", "model", "site", "clean_auc", "ruler_auc", "dP_signed", "dP_abs", "flip", "ruler_mass", "null_clean", "map_sim"]].round(3).to_string(index=False))


def _none(cfg, s, sd):
    return False


if __name__ == "__main__":
    main()
