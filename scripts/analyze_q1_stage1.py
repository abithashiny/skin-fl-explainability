"""Q1 Revision - Stage 1 Analysis: Single source-of-truth statistical analysis.

Reads ONLY `results_q1_stage1/all_predictions.csv` and computes:
  1. Per-seed paired dP = mean(P_mal(planted) - P_mal(none)) on ruled S6 test images
     (evaluated on clean client S1 and mean across S1-S3).
  2. Clean ROC-AUC on S1, S2, S3.
  3. Redefined closure against the MATCHED ruler-free control:
        c = (dP_base - dP_AUG) / (dP_base - dP_matched)
  4. Two-stage cluster bootstrap 95% CIs (stage 1: resample seeds, stage 2: resample lesion group_id).
  5. Exact sign-flip permutation test over paired seeds.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def exact_sign_flip_p(diffs: np.ndarray) -> float:
    """Two-sided exact sign-flip permutation test over paired seed differences."""
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[~np.isnan(diffs)]
    n = len(diffs)
    if n == 0:
        return float("nan")
    obs = abs(np.mean(diffs))
    if n <= 16:
        signs = list(itertools.product([-1.0, 1.0], repeat=n))
        ge = sum(1 for s in signs if abs(np.mean(diffs * np.array(s))) >= obs - 1e-12)
        return float(ge / len(signs))
    rng = np.random.default_rng(0)
    ge = 0
    B = 10000
    for _ in range(B):
        s = rng.choice([-1.0, 1.0], size=n)
        if abs(np.mean(diffs * s)) >= obs - 1e-12:
            ge += 1
    return float((ge + 1) / (B + 1))


def two_stage_bootstrap_ci(seed_group_vals: dict, n_boot: int = 2000, seed: int = 0) -> tuple:
    """Stage 1: resample seeds with replacement. Stage 2: within each seed, resample lesion group_ids."""
    rng = np.random.default_rng(seed)
    seeds = list(seed_group_vals.keys())
    if not seeds:
        return (float("nan"), float("nan"))
    boot = []
    for _ in range(n_boot):
        sidx = rng.integers(0, len(seeds), size=len(seeds))
        seed_means = []
        for idx in sidx:
            gvals = seed_group_vals[seeds[idx]]  # array of group-level mean values
            if len(gvals) == 0:
                continue
            gidx = rng.integers(0, len(gvals), size=len(gvals))
            seed_means.append(float(np.mean(gvals[gidx])))
        if seed_means:
            boot.append(float(np.mean(seed_means)))
    if not boot:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return (float(lo), float(hi))


def compute_paired_dp_by_group(df_arm: pd.DataFrame) -> dict:
    """Returns { (split_seed, train_seed): np.ndarray of group-level mean(p_planted - p_none) }."""
    out = {}
    for (ss, ts), grp in df_arm.groupby(["split_seed", "train_seed"]):
        p_df = grp[grp["condition"] == "planted"][["image_id", "group_id", "p_mal", "art_present"]].rename(columns={"p_mal": "p_p"})
        n_df = grp[grp["condition"] == "none"][["image_id", "p_mal"]].rename(columns={"p_mal": "p_n"})
        m = p_df.merge(n_df, on="image_id")
        m = m[m["art_present"] == 1]
        if m.empty:
            continue
        m["diff"] = m["p_p"] - m["p_n"]
        gmeans = m.groupby("group_id")["diff"].mean().to_numpy(dtype=float)
        out[(int(ss), int(ts))] = gmeans
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results_q1_stage1")
    ap.add_argument("--ckpt-tag", default="best", choices=["best", "last"])
    ap.add_argument("--eval-client", default="S1")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    rdir = Path(args.results_dir)
    pred_path = rdir / "all_predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"{pred_path} not found. Run scripts/run_q1_stage1.py first.")

    df = pd.read_csv(pred_path)
    df = df[(df["ckpt_tag"] == args.ckpt_tag) & (df["eval_client"] == args.eval_client)]

    methods = sorted(df["method"].unique())
    arms = ["baseline", "matched", "no_s6", "aug", "reversed"]

    rows = []
    summary = {"ckpt_tag": args.ckpt_tag, "eval_client": args.eval_client, "methods": {}}

    for m in methods:
        mdf = df[df["method"] == m]
        dp_by_arm = {}
        summary["methods"][m] = {}
        for arm in arms:
            adf = mdf[mdf["arm"] == arm]
            if adf.empty:
                continue
            gmap = compute_paired_dp_by_group(adf)
            seed_means = {k: float(np.mean(v)) for k, v in gmap.items()}
            dp_by_arm[arm] = seed_means
            mean_dp = float(np.mean(list(seed_means.values()))) if seed_means else float("nan")
            ci_lo, ci_hi = two_stage_bootstrap_ci(gmap, n_boot=args.n_boot)

            # Clean AUC on S1-S3
            clean_aucs = []
            for (ss, ts), grp in adf[adf["condition"] == "clean"].groupby(["split_seed", "train_seed"]):
                site_aucs = []
                for s, sgrp in grp.groupby("site"):
                    if sgrp["label"].nunique() == 2:
                        site_aucs.append(roc_auc_score(sgrp["label"], sgrp["p_mal"]))
                if site_aucs:
                    clean_aucs.append(float(np.mean(site_aucs)))
            mean_auc = float(np.mean(clean_aucs)) if clean_aucs else float("nan")

            summary["methods"][m][arm] = {
                "n_seeds": len(seed_means),
                "dP_mean": mean_dp,
                "dP_ci_lo": ci_lo,
                "dP_ci_hi": ci_hi,
                "clean_auc_mean": mean_auc,
            }
            rows.append(
                {
                    "method": m,
                    "arm": arm,
                    "n_seeds": len(seed_means),
                    "dP_mean": mean_dp,
                    "dP_ci_lo": ci_lo,
                    "dP_ci_hi": ci_hi,
                    "clean_auc_mean": mean_auc,
                }
            )

        # Paired tests & closure vs matched control
        if "baseline" in dp_by_arm and "matched" in dp_by_arm:
            common = sorted(set(dp_by_arm["baseline"]) & set(dp_by_arm["matched"]))
            diffs = np.array([dp_by_arm["baseline"][k] - dp_by_arm["matched"][k] for k in common])
            summary["methods"][m]["base_minus_matched_mean"] = float(np.mean(diffs)) if len(diffs) else float("nan")
            summary["methods"][m]["base_minus_matched_p_exact"] = exact_sign_flip_p(diffs)
            if "aug" in dp_by_arm:
                c_common = sorted(set(common) & set(dp_by_arm["aug"]))
                if c_common:
                    db = np.mean([dp_by_arm["baseline"][k] for k in c_common])
                    dm = np.mean([dp_by_arm["matched"][k] for k in c_common])
                    da = np.mean([dp_by_arm["aug"][k] for k in c_common])
                    denom = db - dm
                    summary["methods"][m]["closure_vs_matched"] = float((db - da) / denom) if abs(denom) > 1e-6 else float("nan")
                    aug_diffs = np.array([dp_by_arm["baseline"][k] - dp_by_arm["aug"][k] for k in c_common])
                    summary["methods"][m]["base_minus_aug_p_exact"] = exact_sign_flip_p(aug_diffs)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(rdir / "summary_table.csv", index=False)
    (rdir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== Q1 Stage 1 Summary (ckpt={args.ckpt_tag}, eval_client={args.eval_client}) ===")
    if not out_df.empty:
        print(out_df.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    for m, info in summary["methods"].items():
        if "closure_vs_matched" in info:
            print(
                f"  [{m}] base-matched={info['base_minus_matched_mean']:+.4f} "
                f"(exact p={info['base_minus_matched_p_exact']:.4f}) | "
                f"closure_vs_matched={info['closure_vs_matched']*100:.1f}% "
                f"(base-aug exact p={info['base_minus_aug_p_exact']:.4f})"
            )
    print(f"\nSaved: {rdir / 'summary_table.csv'} and {rdir / 'summary.json'}")


if __name__ == "__main__":
    main()
