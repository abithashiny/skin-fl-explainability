"""Presentation figures for the final report -> reports/figures/*.png.  Everything is drawn from saved results (nothing typed in by hand).

    python scripts/make_figures.py [--seed 0]

fig1 workflow            fig2 centralized vs federated (own-site test AUC)       fig3 prediction change under the ruler (paired, 95% CI)
fig4 example images with / without / moved ruler (S6 = SYNTHETIC artifact site)  fig5 Grad-CAM + Integrated Gradients on the same images, baseline vs SC
fig6 baseline vs selective consistency (several measures)
A figure whose inputs are missing is skipped with a message. Example images are the FIRST artifact-bearing test images per label, chosen by rule, not by outcome."""
import argparse
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch

from artifact_experiment import gather
from sfx.data.artifacts import MovedRuler, build_artifact
from sfx.data.dataset import IMAGENET_MEAN, IMAGENET_STD
from sfx.train.consistency import cam_to_map
from sfx.train.registry import load_model_file
from sfx.utils.config import load_config
from sfx.xai.ig import integrated_gradients

OUT = Path("reports/figures")
SYN = "SYNTHETIC ruler artifact in simulated site S6"
C = {"base": "#4c72b0", "sc": "#dd8452", "abl": "#8c8c8c", "ctl": "#55a868", "local": "#c44e52", "reg": "#8172b3"}


def unnorm(x):
    return (x * IMAGENET_STD[0] + IMAGENET_MEAN[0]).clamp(0, 1).permute(1, 2, 0).numpy() if x.ndim == 3 else None


def fig1():
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.axis("off")
    boxes = [(0.00, 0.62, "ISIC 2019\n24,464 images\n(AK excluded)", "#dbe7f5"), (0.21, 0.62, "Sites (inferred from\nsource + simulated)\nS1 HAM  S2 BCN  S3 MSK\nS4,S5 shifts  S6 = S1+ruler", "#dbe7f5"),
             (0.42, 0.62, "Lesion-grouped\ntrain / val / test\n(seeded, no leakage)", "#dbe7f5"), (0.63, 0.62, "Training (CPU demo scale)\nlocal  central\nFedAvg  FedPer  FedBN  (Ditto*)", "#f5e6d3"),
             (0.84, 0.62, "Checkpoint: mean\nper-site val ROC-AUC\n(test never used)", "#f5e6d3"),
             (0.00, 0.08, "Artifact study (paired)\nsame S6 test images:\nclean / ruler / reversed / moved", "#e3f1e0"), (0.27, 0.08, "Grad-CAM + Integrated Gradients\nfixed probe set, sanity checks", "#e3f1e0"),
             (0.54, 0.08, "SELECTIVE CONSISTENCY\nS6 client: image vs same image\nwithout / moved ruler (same model)", "#f8dcdc"), (0.81, 0.08, "Evaluate vs baseline:\nAUC, sens/spec, calibration,\nflips, stability, guards", "#e3f1e0")]
    for x, y, t, col in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 0.17, 0.30, boxstyle="round,pad=0.01", fc=col, ec="#444", lw=1))
        ax.text(x + 0.085, y + 0.15, t, ha="center", va="center", fontsize=8.5)
    for x in (0.17, 0.38, 0.59, 0.80):
        ax.annotate("", xy=(x + 0.04, 0.77), xytext=(x + 0.005, 0.77), arrowprops=dict(arrowstyle="->"))
    for x in (0.17, 0.44, 0.71):
        ax.annotate("", xy=(x + 0.10, 0.23), xytext=(x + 0.005, 0.23), arrowprops=dict(arrowstyle="->"))
    ax.annotate("", xy=(0.09, 0.40), xytext=(0.72, 0.60), arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.15"))
    ax.set_xlim(-0.01, 1.02); ax.set_ylim(0, 1)
    ax.set_title("Workflow. Red = proposed method. S4-S6 are simulated conditions, S1-S3 are source-dataset partitions (not verified hospitals). *Ditto: see final status.", fontsize=9)
    fig.savefig(OUT / "fig1_workflow.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig2(cfg_tables="results_v1/tables/all_results_long.csv"):
    if not Path(cfg_tables).exists():
        print("fig2 skipped"); return
    d = pd.read_csv(cfg_tables)
    own = d[(d["owner"] == "global") | (d["owner"] == d["eval_site"]) | (d["setup"] == "fedavg")]
    own = own.drop_duplicates(["setup", "seed", "model", "eval_site"]) if True else own
    setups = [s for s in ("local", "central", "fedavg", "fedper", "fedbn", "ditto") if s in set(own["setup"])]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [3, 3]})
    for a, sites, ttl in ((ax[0], ["S1", "S2", "S3"], "Source-dataset partitions S1-S3"), (ax[1], ["S4", "S5", "S6"], "SIMULATED conditions: S4/S5 shifts; S6 = S1 + ruler (tested with ruler as planted)")):
        w = 0.8 / len(setups)
        for k, s in enumerate(setups):
            v = [own[(own.setup == s) & (own.eval_site == t)]["auc"].mean() for t in sites]
            a.bar(np.arange(len(sites)) + k * w, v, w, label=s)
            for i, x in enumerate(v):
                if np.isfinite(x):
                    a.text(i + k * w, x + 0.005, f"{x:.2f}", ha="center", fontsize=6.5, rotation=90)
        a.set_xticks(np.arange(len(sites)) + 0.4 - w / 2); a.set_xticklabels(sites); a.set_ylim(0.4, 1.0); a.set_ylabel("test ROC-AUC (own-site model)"); a.set_title(ttl, fontsize=9)
    ax[0].legend(fontsize=7, ncol=3)
    fig.suptitle("Centralized vs local vs federated (seed 0, 128 px demo scale, one seed: no ranking claim). Personalized methods are not evaluated on S4-S6.", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig2_central_vs_federated.png", dpi=150); plt.close(fig)


def load_dp():
    rows = []
    for path, key in (("results_v1/artifact_experiment/artifact_experiment.json", None), ("results_v1/artifact_experiment_s6client/artifact_experiment.json", None)):
        if Path(path).exists():
            R = json.load(open(path))
            for n, r in R["models"].items():
                if not any(x["model"] == n for x in rows):
                    rows.append({"model": n, **r["dP_only_images_with_artifact"], "flip": r["pred_flip_rate_when_artifact_removed(images with artifact)"], "moved": r["moved_dP_vs_none_images_with_artifact"]["mean"]})
    return rows


def fig3(seed):
    rows = load_dp()
    sc_path = Path(f"results_v1/consistency_eval/seed{seed}/results.json")
    if sc_path.exists():
        R = json.load(open(sc_path))
        for n in ("FedAvg+S6+SC-TV (whole-map term)", "FedAvg+S6+SC (prediction term only)", "FedAvg+S6+SC-region (localised term)", "FedBN+S6 +SC, client S6", "FedBN+S6 +SC, client S1"):
            if n in R["B_artifact_sensitivity"]:
                b = R["B_artifact_sensitivity"][n]
                rows.append({"model": n, **b["dP_planted_minus_clean (images with ruler)"], "flip": b["pred_flip_rate_ruler_removed (images with ruler)"], "moved": b["dP_moved_minus_clean (images with ruler)"]["mean"]})
    if not rows:
        print("fig3 skipped"); return
    order = ["local_S1", "central", "fedavg", "fedper+S6client (client S1", "fedavg+S6client", "FedAvg+S6+SC"]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.8))
    rows = rows[::-1]
    for i, r in enumerate(rows):
        col = C["sc"] if ("SC" in r["model"] or "+SC" in r["model"]) else (C["local"] if "local_S6" in r["model"] else (C["ctl"] if r["model"] in ("local_S1 (same lesions, no artifact)", "central", "fedavg") else C["base"]))
        ax.errorbar(r["mean"], i, xerr=[[r["mean"] - r["lo"]], [r["hi"] - r["mean"]]], fmt="o", color=col, capsize=3)
        ax.plot(r["moved"], i, "x", color=col, alpha=0.7)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r["model"] for r in rows], fontsize=7)
    ax.set_xlabel("change in P(malignant) when the ruler is added (images that carry a ruler; o = mean, bars = 95% bootstrap CI; x = ruler moved to another edge)")
    ax.set_title(f"Prediction change under the {SYN}. Green = never saw S6; orange = selective consistency", fontsize=8.5)
    fig.tight_layout(); fig.savefig(OUT / "fig3_prediction_change.png", dpi=150); plt.close(fig)


def pick_examples(cfg, seed, per_label=2):
    base = build_artifact(cfg)
    data = {c: gather(cfg, "S6", tf, seed) for c, tf in {"none": base.with_mode("none"), "planted": base, "flipped": base.with_mode("flipped"),
                                                         "moved": MovedRuler(base.kind, base.sites, base.p_pos, base.p_neg, base.seed, "planted")}.items()}
    y = data["none"][1]
    has = data["planted"][2].reshape(len(y), -1).any(1)
    idx = [int(i) for lab in (1, 0) for i in np.where(has & (y == lab))[0][:per_label]]
    return data, y, idx


def fig4(cfg, seed):
    data, y, idx = pick_examples(cfg, seed)
    has = data["planted"][2].reshape(len(y), -1).any(1)
    no_ruler = [int(i) for lab in (1, 0) for i in np.where(~has & (y == lab))[0][:1]]      # images WITHOUT a planted ruler: the reversed condition adds one
    rows = idx + no_ruler
    fig, ax = plt.subplots(len(rows), 4, figsize=(9, 2.3 * len(rows)))
    for r, i in enumerate(rows):
        for c, cond in enumerate(("none", "planted", "moved", "flipped")):
            a = ax[r, c]
            a.imshow(unnorm(data[cond][0][i])); a.axis("off")
            if data[cond][2][i].any():
                a.contour(data[cond][2][i].astype(float), levels=[0.5], colors="yellow", linewidths=0.8)
            if r == 0:
                a.set_title({"none": "ruler removed (clean)", "planted": "ruler as planted", "moved": "ruler moved (edge)", "flipped": "association reversed"}[cond], fontsize=8)
        tag = "ruler planted" if i in idx else "NO ruler planted"
        ax[r, 0].text(-0.05, 0.5, f"{'malignant' if y[i] else 'benign'}" + chr(10) + tag, transform=ax[r, 0].transAxes, ha="right", va="center", fontsize=6.5)
    msg = (f"{SYN} (yellow = ruler pixels). Same test image in every row. Rows 1-4: first test images that carry a ruler (2 malignant, 2 benign); "
           "rows 5-6: first images without one, where the reversed association ADDS a ruler. Chosen by rule, not by model outcome.")
    fig.suptitle(chr(10).join(textwrap.wrap(msg, 120)), fontsize=7.5)
    fig.tight_layout(); fig.savefig(OUT / "fig4_ruler_examples.png", dpi=150); plt.close(fig)


def heat(ax, img, h, title):
    ax.imshow(img); ax.imshow(h, cmap="jet", alpha=0.5, vmin=0, vmax=max(float(h.max()), 1e-12)); ax.axis("off"); ax.set_title(title, fontsize=6.5)


def fig5(cfg, seed, paths):
    """paths: {label: model path}; first entry = baseline. Grad-CAM (malignant score) clean + planted for the baseline, planted for each SC variant, IG for baseline."""
    paths = {k: v for k, v in paths.items() if Path(v).exists()}
    if len(paths) < 2:
        print("fig5 skipped (models missing)"); return
    models = {k: load_model_file(v) for k, v in paths.items()}
    names = list(models)
    data, y, idx = pick_examples(cfg, seed, per_label=1)
    S = data["none"][0].shape[-1]
    ncol = 2 + 2 + (len(names) - 1) + 1
    fig, ax = plt.subplots(len(idx), ncol, figsize=(2.1 * ncol, 2.3 * len(idx)))
    gc = lambda m, x: cam_to_map(m.forward_cam(x, None)[1].detach(), S)[0].numpy()  # noqa: E731
    for r, i in enumerate(idx):
        xc, xp = data["none"][0][i:i + 1], data["planted"][0][i:i + 1]
        imgs = [unnorm(xc[0]), unnorm(xp[0])]
        ax[r, 0].imshow(imgs[0]); ax[r, 1].imshow(imgs[1]); ax[r, 0].axis("off"); ax[r, 1].axis("off")
        ax[r, 0].set_title(f"clean ({'malignant' if y[i] else 'benign'})", fontsize=6.5); ax[r, 1].set_title("with ruler", fontsize=6.5)
        with torch.no_grad():
            pr = {n: [float(torch.softmax(models[n](x, None), 1)[0, 1]) for x in (xc, xp)] for n in names}
        b = names[0]
        heat(ax[r, 2], imgs[0], gc(models[b], xc), f"{b}: clean, P={pr[b][0]:.2f}"); heat(ax[r, 3], imgs[1], gc(models[b], xp), f"{b}: ruler, P={pr[b][1]:.2f}")
        for k, n in enumerate(names[1:]):
            heat(ax[r, 4 + k], imgs[1], gc(models[n], xp), f"{n}: ruler, P={pr[n][1]:.2f}")
        h = integrated_gradients(models[b], xp, None, "malignant", steps=16)[0].numpy()
        heat(ax[r, ncol - 1], imgs[1], h, f"{b}: IG, black baseline")
    msg = (f"{SYN}. Grad-CAM = malignant score, layer4 (rectified; blank = no positive malignant evidence). Whole-map SC maps are corner-focused and localised SC maps are a centred blob in BOTH the malignant "
           "and the benign example (image-independent patterns, see report); pred-only SC resembles the baseline. IG with a black baseline barely sees the dark ruler, so it cannot test reliance. Examples chosen by rule (first with-ruler image per label).")
    fig.suptitle(chr(10).join(textwrap.wrap(msg, 190)), fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig5_gradcam_ig_examples.png", dpi=150); plt.close(fig)


def fig6(seed):
    p = Path(f"results_v1/consistency_eval/seed{seed}/results.json")
    if not p.exists():
        print("fig6 skipped"); return
    R = json.load(open(p))
    names = [n for n in ("FedAvg+S6 baseline", "FedAvg+S6+SC (prediction term only)", "FedAvg+S6+SC-TV (whole-map term)", "FedAvg+S6+SC-region (localised term)", "FedAvg, no S6 (control)") if n in R["B_artifact_sensitivity"]]
    col = {"FedAvg+S6 baseline": C["base"], "FedAvg+S6+SC-TV (whole-map term)": C["sc"], "FedAvg+S6+SC (prediction term only)": C["abl"], "FedAvg+S6+SC-region (localised term)": C["reg"], "FedAvg, no S6 (control)": C["ctl"]}
    short = {"FedAvg+S6 baseline": "baseline", "FedAvg+S6+SC (prediction term only)": "SC pred-only", "FedAvg+S6+SC-TV (whole-map term)": "SC whole-map", "FedAvg+S6+SC-region (localised term)": "SC localised", "FedAvg, no S6 (control)": "no-S6 control"}
    panels = [("change in P(malignant)\nwhen ruler added (lower = less reliance)", lambda n: R["B_artifact_sensitivity"][n]["dP_planted_minus_clean (images with ruler)"]["mean"],
               lambda n: (R["B_artifact_sensitivity"][n]["dP_planted_minus_clean (images with ruler)"]["lo"], R["B_artifact_sensitivity"][n]["dP_planted_minus_clean (images with ruler)"]["hi"])),
              ("prediction flip rate\n(ruler removed, images with ruler)", lambda n: R["B_artifact_sensitivity"][n]["pred_flip_rate_ruler_removed (images with ruler)"], None),
              ("AUC drop when association\nreversed (planted - reversed)", lambda n: R["B_artifact_sensitivity"][n]["AUC drop when association reversed (planted - flipped)"], None),
              ("Grad-CAM mass on ruler / area\n(planted image; 1 = uniform)", lambda n: R["C_explanations"][n]["mass on ruler region / area: planted image"], None),
              ("explanation instability TV\n(clean vs planted; lower = stabler)", lambda n: R["C_explanations"][n]["stability TV(clean, planted) mean [lower = more stable]"], None),
              ("clean-image AUC on S6 test\n(retained performance)", lambda n: R["A_classification"][n]["none"]["auc"], None),
              ("null-map rate, malignant imgs\n(guard: blank maps)", lambda n: R["D_guards"][n]["null-map rate, malignant images"], None),
              ("S3 lesion mass / area\n(guard; centre blob = %.2f)" % R["D_guards"].get("centre-blob reference (not a model)", {}).get("S3 lesion mass / area", float("nan")), lambda n: R["D_guards"][n].get("S3 lesion mass / area (mean over non-null maps)", float("nan")), None)]
    fig, ax = plt.subplots(2, 5, figsize=(17, 6.4))
    for a in ax.ravel()[len(panels):]:
        a.axis("off")
    for a, (title, f, ci) in zip(ax.ravel(), panels):
        v = [f(n) for n in names]
        err = None
        if ci:
            lo, hi = zip(*[ci(n) for n in names]); err = [np.array(v) - np.array(lo), np.array(hi) - np.array(v)]
        a.bar(range(len(names)), v, color=[col[n] for n in names], yerr=err, capsize=3)
        for i, x in enumerate(v):
            a.text(i, x, f"{x:.2f}", ha="center", va="bottom", fontsize=7)
        a.set_xticks(range(len(names))); a.set_xticklabels([short[n] for n in names], fontsize=7, rotation=20)
        a.set_title(title, fontsize=8)
    fig.suptitle(f"Baseline vs selective consistency (FedAvg with S6 client; {SYN}; split seed {seed}; one training seed). Bars with CIs = paired bootstrap over test images.", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig6_baseline_vs_sc.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="configs/v1_cpu.yaml")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(a.config)
    torch.set_num_threads(4)
    todo = a.only.split(",") if a.only else ["1", "2", "3", "4", "5", "6"]
    if "1" in todo: fig1()
    if "2" in todo: fig2()
    if "3" in todo: fig3(a.seed)
    if "4" in todo: fig4(cfg, a.seed)
    if "5" in todo:
        fig5(cfg, a.seed, {"baseline": f"results_v1/runs_s6client/fedavg_seed{a.seed}/models/global.pt", "SC whole-map": f"results_v1/runs_s6client_sc/fedavg_seed{a.seed}/models/global.pt",
                           "SC pred-only": f"results_v1/runs_s6client_sc_predonly/fedavg_seed{a.seed}/models/global.pt", "SC localised": f"results_v1/runs_s6client_sc_region/fedavg_seed{a.seed}/models/global.pt"})
    if "6" in todo: fig6(a.seed)
    print("figures in", OUT, sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
