"""Q1 Revision - Stage 2 Analysis: Slope, 95% Bootstrap CI, R^2, and Monotonic Trend Test."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def fit_slope_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(x)
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(x[idx]) > 1e-9:
            bs.append(np.polyfit(x[idx], y[idx], 1)[0])
    lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (float("nan"), float("nan"))
    rho, p_sp = spearmanr(x, y)
    return {
        "slope": float(slope),
        "slope_ci_lo": float(lo),
        "slope_ci_hi": float(hi),
        "intercept": float(intercept),
        "r2": float(r2),
        "spearman_rho": float(rho),
        "spearman_p": float(p_sp),
    }


def main():
    rdir = Path("results_q1_stage2")
    df = pd.read_csv(rdir / "stage2_runs.csv")
    print("\n=== Q1 Stage 2 Dose-Response Summary ===")
    summary = {"sweeps": {}}
    for sweep, g in df.groupby("sweep"):
        tbl = g.groupby("tag")[["delta_realized", "prev_realized", "artifact_weight", "effective_corr", "dP_ruled", "clean_val_auc"]].mean()
        print(f"\n--- Sweep: {sweep} ---")
        print(tbl.to_string(float_format=lambda x: f"{x:.4f}"))
        summary["sweeps"][sweep] = tbl.reset_index().to_dict(orient="records")

    # Dose-response fit: dP_ruled vs effective_corr (client_weight * realized_delta)
    dr = df[df["sweep"].isin(["assoc", "weight", "multi_client", "disjoint"])].dropna(subset=["effective_corr", "dP_ruled"])
    fit = fit_slope_ci(dr["effective_corr"].to_numpy(), dr["dP_ruled"].to_numpy())
    summary["dose_response_fit"] = fit
    print(
        f"\n[Dose-Response Fit: dP_ruled ~ effective_corr] "
        f"slope={fit['slope']:+.4f} (95% CI [{fit['slope_ci_lo']:+.4f}, {fit['slope_ci_hi']:+.4f}]), "
        f"R^2={fit['r2']:.4f}, Spearman rho={fit['spearman_rho']:+.4f} (p={fit['spearman_p']:.2e})"
    )
    (rdir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved: {rdir / 'summary.json'}")


if __name__ == "__main__":
    main()
