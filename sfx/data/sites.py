"""MODULE 4: virtual hospitals (sites) and lesion-grouped train/val/test splits.

S1, S2, S3 : real sites = the three source institutions inside ISIC 2019 (HAM, BCN, MSK; configurable).
S4, S5     : SIMULATED population shift. Lesion groups are carved out of one real site by age range, body site and a
             target malignant prior, then removed from that site. Groups never overlap between sites.
S6         : SIMULATED artifact site. Exact copy of a source site; Module 5 plants a label-correlated artifact in it.
Splits are made per site by LESION GROUP (all images of a lesion stay together) and stratified by label."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from sfx.data.preprocess import load_cache
from sfx.utils.config import cache_dir, results_dir
from sfx.utils.io import save_json
from sfx.utils.log import get_logger

log = get_logger()
MEMBER_COLS = ["uid", "orig_uid", "site", "site_type", "copy_of", "provenance", "group_id", "label",
               "age_approx", "anatom_site_general", "sex", "cache_row", "has_mask"]


def _group_table(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("group_id").agg(label=("label", "max"), age=("age_approx", "first"), body=("anatom_site_general", "first")).reset_index()


def carve_shifted(source: pd.DataFrame, specs: dict, rng: np.random.Generator) -> Tuple[Dict[str, set], dict]:
    grp = _group_table(source)
    n_total = len(grp)
    taken: set = set()
    chosen: Dict[str, set] = {}
    achieved = {}
    for site, spec in specs.items():
        cand = grp[~grp["group_id"].isin(taken)]
        if spec.get("age_range"):
            lo, hi = spec["age_range"]
            cand = cand[cand["age"].between(lo, hi)]
        if spec.get("anatom_sites"):
            cand = cand[cand["body"].isin(spec["anatom_sites"])]
        prior = float(spec["malignant_prior"])
        mal, ben = cand[cand["label"] == 1], cand[cand["label"] == 0]
        n_target = int(round(float(spec["fraction_of_source"]) * n_total))
        caps = [n_target]
        if prior > 0:
            caps.append(int(len(mal) // prior))
        if prior < 1:
            caps.append(int(len(ben) // (1 - prior)))
        n = max(min(caps), 0)
        n_mal = min(int(round(prior * n)), len(mal))
        n_ben = min(n - int(round(prior * n)), len(ben))
        pick = pd.concat([mal.sample(n=n_mal, random_state=int(rng.integers(1 << 30))),
                          ben.sample(n=n_ben, random_state=int(rng.integers(1 << 30)))])
        chosen[site] = set(pick["group_id"])
        taken |= chosen[site]
        achieved[site] = {"n_groups": len(pick), "target_groups": n_target, "target_prior": prior,
                          "achieved_prior": float(pick["label"].mean()) if len(pick) else float("nan"),
                          "n_candidates": len(cand)}
        if len(pick) < n_target:
            log.warning(f"{site}: only {len(pick)} lesion groups available (target {n_target}). The filter (age/body site/prior) may be too narrow for this data.")
    return chosen, achieved


def build_sites(index: pd.DataFrame, scfg: dict) -> Tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(int(scfg.get("site_seed", 0)))
    pool = index[~index["is_duplicate"]].copy()
    notes: dict = {"skipped": [], "shifted": {}, "dropped_duplicates": int(index["is_duplicate"].sum())}
    sites: Dict[str, pd.DataFrame] = {}
    for site, d in scfg["real"].items():
        sub = pool[pool["provenance"] == d["provenance"]].copy()
        if sub.empty:
            notes["skipped"].append(f"{site} (no images with provenance '{d['provenance']}')")
            continue
        sub["site"], sub["site_type"], sub["copy_of"] = site, "real", ""
        sites[site] = sub
    shifted = scfg.get("shifted")
    if shifted:
        src_site = shifted["source_site"]
        specs = {k: v for k, v in shifted.items() if k != "source_site"}
        if src_site not in sites:
            notes["skipped"].append(f"{', '.join(specs)} (source site {src_site} unavailable)")
        else:
            src = sites[src_site]
            chosen, notes["shifted"] = carve_shifted(src, specs, rng)
            taken = set().union(*chosen.values()) if chosen else set()
            for site, gids in chosen.items():
                sub = src[src["group_id"].isin(gids)].copy()
                sub["site"], sub["site_type"], sub["copy_of"] = site, "simulated_shift", ""
                sites[site] = sub
            sites[src_site] = src[~src["group_id"].isin(taken)].copy()
    for site, spec in (scfg.get("artifact") or {}).items():
        if spec["copy_of"] not in sites:
            notes["skipped"].append(f"{site} (source site {spec['copy_of']} unavailable)")
            continue
        sub = sites[spec["copy_of"]].copy()
        sub["uid"] = sub["uid"] + f"__{site}"
        sub["site"], sub["site_type"], sub["copy_of"] = site, "simulated_artifact", spec["copy_of"]
        sites[site] = sub
    members = pd.concat(sites.values(), ignore_index=True)
    members["orig_uid"] = members["uid"].str.replace(r"__S\d+$", "", regex=True)
    return members[MEMBER_COLS].sort_values(["site", "uid"]).reset_index(drop=True), notes


def stratified_group_split(grp: pd.DataFrame, fractions, rng: np.random.Generator) -> Dict[str, str]:
    out: Dict[str, str] = {}
    f_tr, f_va = fractions[0], fractions[1]
    for _, g in grp.groupby("label"):
        ids = g["group_id"].to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        n_tr, n_va = int(round(f_tr * n)), int(round(f_va * n))
        if n >= 3:
            n_va = max(n_va, 1)
            n_tr = min(max(n_tr, 1), n - n_va - 1)
        for k, gid in enumerate(ids):
            out[gid] = "train" if k < n_tr else ("val" if k < n_tr + n_va else "test")
    return out


def make_splits(members: pd.DataFrame, fractions, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, split_of_orig = [], {}
    for site in sorted(members["site"].unique()):
        sub = members[members["site"] == site]
        if sub["site_type"].iloc[0] == "simulated_artifact":
            continue
        grp = sub.groupby("group_id").agg(label=("label", "max")).reset_index()
        mapping = stratified_group_split(grp, fractions, rng)
        for uid, orig, gid in zip(sub["uid"], sub["orig_uid"], sub["group_id"]):
            rows.append((seed, uid, site, mapping[gid]))
            split_of_orig[(site, orig)] = mapping[gid]
    for site in sorted(members["site"].unique()):
        sub = members[members["site"] == site]
        if sub["site_type"].iloc[0] != "simulated_artifact":
            continue
        for uid, orig in zip(sub["uid"], sub["orig_uid"]):
            rows.append((seed, uid, site, split_of_orig[(sub["copy_of"].iloc[0], orig)]))
    return pd.DataFrame(rows, columns=["seed", "uid", "site", "split"])


def validate(members: pd.DataFrame, splits: pd.DataFrame) -> None:
    plain = members[members["site_type"] != "simulated_artifact"]
    per = plain.groupby("group_id")["site"].nunique()
    assert (per == 1).all(), f"lesion groups in more than one site: {per[per > 1].index.tolist()[:5]}"
    m = members.merge(splits, on=["uid", "site"])
    assert len(m) == len(members) * splits["seed"].nunique(), "splits do not cover all members once per seed"
    per = m.groupby(["seed", "site", "group_id"])["split"].nunique()
    assert (per == 1).all(), "a lesion group appears in more than one split within a site"
    for seed, g in m[m["site_type"] == "simulated_artifact"].groupby("seed"):
        for site, gs in g.groupby("site"):
            src = m[(m["seed"] == seed) & (m["site"] == gs["copy_of"].iloc[0])].set_index("orig_uid")["split"]
            assert (gs.set_index("orig_uid")["split"] == src.reindex(gs["orig_uid"]).to_numpy()).all(), "artifact copy split differs from its source"


def site_summary(members: pd.DataFrame, splits: pd.DataFrame, seed: int) -> pd.DataFrame:
    m = members.merge(splits[splits["seed"] == seed], on=["uid", "site"])
    rows = []
    for site, g in m.groupby("site"):
        row = {"site": site, "type": g["site_type"].iloc[0], "provenance": g["provenance"].iloc[0], "copy_of": g["copy_of"].iloc[0],
               "n_images": len(g), "n_lesion_groups": g["group_id"].nunique(), "malignant_prior": round(float(g["label"].mean()), 3),
               "age_median": float(g["age_approx"].median()) if g["age_approx"].notna().any() else float("nan"),
               "frac_with_expert_mask": round(float(g["has_mask"].mean()), 3)}
        for s in ("train", "val", "test"):
            row[f"n_{s}"] = int((g["split"] == s).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def load_members(cfg):
    out = results_dir(cfg, 4)
    return pd.read_csv(out / "site_membership.csv"), pd.read_csv(out / "splits.csv")


def run_module4(cfg, force: bool = False) -> pd.DataFrame:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = results_dir(cfg, 4)
    scfg, spcfg = cfg["sites"], cfg["splits"]
    _, _, index = load_cache(cache_dir(cfg))
    members, notes = build_sites(index, scfg)
    splits = pd.concat([make_splits(members, spcfg["fractions"], int(s)) for s in spcfg["seeds"]], ignore_index=True)
    validate(members, splits)
    members.to_csv(out / "site_membership.csv", index=False)
    splits.to_csv(out / "splits.csv", index=False)
    summary = site_summary(members, splits, int(spcfg["seeds"][0]))
    summary.to_csv(out / "site_summary.csv", index=False)
    save_json(notes, out / "site_build_notes.json")
    for s in notes["skipped"]:
        log.warning(f"skipped: {s}")
    log.info("\n" + summary.to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    order = summary["site"].tolist()
    ax[0].bar(order, summary["malignant_prior"], color="#4c72b0")
    ax[0].set_ylim(0, 1)
    ax[0].set_title("Malignant fraction per site")
    data = [members[(members["site"] == s)]["age_approx"].dropna().to_numpy() for s in order]
    ax[1].boxplot([d if len(d) else np.array([np.nan]) for d in data], showfliers=False)
    ax[1].set_xticks(range(1, len(order) + 1))
    ax[1].set_xticklabels(order)
    ax[1].set_title("Patient age per site")
    fig.tight_layout()
    fig.savefig(out / "site_distributions.png", dpi=105)
    plt.close(fig)
    log.info(f"Module 4 done -> {out}  (check site_summary.csv)")
    return summary
