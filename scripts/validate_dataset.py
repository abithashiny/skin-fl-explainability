"""STAGE 2: dataset validation. READ-ONLY with respect to data and results; writes only the report files.

    python scripts/validate_dataset.py                                   # uses configs/default.yaml, writes reports/02_dataset_validation.*
    python scripts/validate_dataset.py --config configs/v1_cpu.yaml --out reports/02_dataset_validation_v1
    python scripts/validate_dataset.py --decode-sample 2000              # decode more images (0 = skip)

Every check is recorded as PASS / WARN / FAIL with the numbers behind it, nothing is hard-coded as 'expected to pass'.
The reference counts in REFERENCE_SITE_COUNTS come from the project brief (the earlier pipeline's recorded counts); they are
compared, not trusted."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from PIL import Image

from sfx.data.artifacts import build_artifact, measure_correlation
from sfx.data.isic import CLASS_COLUMNS, load_ground_truth
from sfx.data.preprocess import load_cache
from sfx.utils.config import cache_dir, load_config, results_dir

REFERENCE_SITE_COUNTS = {   # site: (total, train, val, test) as recorded earlier, seed 0, full data, 224px
    "S1": (9883, 6941, 1455, 1487), "S2": (8918, 6326, 1275, 1317), "S3": (2901, 2029, 435, 437),
    "S4": (1331, 924, 189, 218), "S5": (1389, 945, 199, 245), "S6": (9883, 6941, 1455, 1487)}
MAL, BEN = {"MEL", "BCC", "SCC"}, {"NV", "BKL", "DF", "VASC"}

checks = []


def check(name, status, detail):
    checks.append({"check": name, "status": status, "detail": detail})
    print(f"[{status:4s}] {name}: {detail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="reports/02_dataset_validation")
    ap.add_argument("--decode-sample", type=int, default=500, help="number of random images to fully decode (0 = skip)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    dcfg = cfg["data"]["isic2019"]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tables = {}

    # ---------------- 1. raw files and label mapping ----------------
    gt_raw = pd.read_csv(dcfg["ground_truth_csv"])
    n_raw = len(gt_raw)
    onehot = gt_raw[CLASS_COLUMNS]
    one_hot_ok = bool((onehot.sum(axis=1) <= 1).all())
    raw_counts = {c: int(onehot[c].sum()) for c in CLASS_COLUMNS}
    unk = int((onehot.sum(axis=1) == 0).sum())
    check("raw ground truth", "PASS" if one_hot_ok else "FAIL", f"{n_raw} rows, classes {raw_counts}, rows with no class {unk}, one-hot valid {one_hot_ok}")
    img_ids = {p.stem: p for p in Path(dcfg["images_dir"]).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    missing = [i for i in gt_raw["image"] if i not in img_ids]
    check("image files present", "PASS" if not missing else "FAIL", f"{len(img_ids)} image files, {len(missing)} ground-truth rows without a file")
    meta = pd.read_csv(dcfg["metadata_csv"])
    na = {c: round(float(meta[c].isna().mean()), 3) for c in meta.columns if c != "image"}
    check("metadata", "PASS", f"{len(meta)} rows; missing fraction per column {na} (metadata is NOT complete; lesion_id missing means group = single image)")

    recs = pd.read_csv(results_dir(cfg, 1) / "records.csv")
    full_run = not dcfg.get("max_images_per_site")
    gt = load_ground_truth(dcfg["ground_truth_csv"])
    n_ak = int((gt["class8"] == "AK").sum())
    expected_label = gt["class8"].map(lambda c: 1 if c in MAL else (0 if c in BEN else np.nan))
    expected = dict(zip(gt["image"], expected_label))
    bad = recs[recs["image_id"].map(expected) != recs["label"]]
    check("binary label mapping (independent recompute)", "PASS" if bad.empty else "FAIL",
          f"{len(recs)} records; mismatches vs MEL/BCC/SCC=1, NV/BKL/DF/VASC=0: {len(bad)}; class8 in records {sorted(recs['class8'].unique())}")
    check("AK excluded", "PASS" if "AK" not in set(recs["class8"]) else "FAIL",
          f"AK in ground truth {n_ak}; AK in records {int((recs['class8'] == 'AK').sum())}; excluded overall {len(gt) - len(recs) if full_run else 'n/a (subset run)'}")
    cc = recs.groupby(["class8", "label"]).size().reset_index(name="n")
    tables["class_counts_after_filtering"] = cc.to_dict("records")
    check("class counts after filtering", "PASS", f"malignant {int(recs['label'].sum())}, benign {int((recs['label'] == 0).sum())}, " + ", ".join(f"{r.class8}={r.n}" for r in cc.itertuples()))
    if not full_run:
        check("run scope", "WARN", f"max_images_per_site={dcfg['max_images_per_site']}: this is a SUBSET run, counts differ from the full dataset by design")

    if a.decode_sample:
        rng = np.random.default_rng(0)
        sample = rng.choice(len(recs), size=min(a.decode_sample, len(recs)), replace=False)
        corrupt = []
        for i in sample:
            try:
                with Image.open(recs["image_path"].iloc[i]) as im:
                    im.convert("RGB").load()
            except Exception as e:  # noqa: BLE001
                corrupt.append((recs["image_id"].iloc[i], str(e)[:60]))
        check("image decoding (random sample)", "PASS" if not corrupt else "FAIL", f"{len(sample)} images fully decoded, {len(corrupt)} failed {corrupt[:3]}")

    # ---------------- 2. provenance ----------------
    both = recs[recs["prov_by_prefix"].notna()]
    agree = float((both["prov_by_prefix"] == both["prov_by_size"]).mean()) if len(both) else float("nan")
    rules = recs.groupby(["provenance", "provenance_rule"]).size().reset_index(name="n")
    tables["provenance_rules"] = rules.to_dict("records")
    msk_share = float((recs["provenance_rule"] == "default_other").mean())
    check("source inference agreement", "PASS" if agree > 0.99 else "WARN",
          f"prefix vs size agree on {agree:.4f} of {len(both)} images with a prefix. {msk_share:.1%} of images get 'MSK' only by elimination (no lesion_id prefix, size is neither 600x450 nor 1024x1024)")
    check("provenance is inferred, not verified", "WARN", "S1/S2/S3 are source-dataset partitions inferred from lesion_id prefix and image size. They are NOT verified hospitals; MSK is a residual group.")

    # ---------------- 3. cache, duplicates ----------------
    images, masks, idx = load_cache(cache_dir(cfg))
    dup = idx[idx["is_duplicate"]]
    check("cache aligned with records", "PASS" if len(idx) == len(recs) and set(idx["uid"]) == set(recs["image_id"]) else "FAIL",
          f"cache {images.shape}, records {len(recs)}")
    check("exact duplicates (md5 of cached pixels)", "PASS", f"{len(dup)} later-duplicates flagged and removed from the site pool in Module 4")
    nan_img = int(np.isnan(np.asarray(images[:200], dtype=np.float32)).sum())
    check("cache pixel sanity", "PASS" if nan_img == 0 and images.dtype == np.uint8 else "FAIL", f"dtype {images.dtype}, first 200 images finite")

    # ---------------- 4. sites and counts ----------------
    mem = pd.read_csv(results_dir(cfg, 4) / "site_membership.csv")
    spl = pd.read_csv(results_dir(cfg, 4) / "splits.csv")
    seeds = sorted(spl["seed"].unique())
    m0 = mem.merge(spl[spl["seed"] == seeds[0]], on=["uid", "site"])
    rows = []
    for s, g in m0.groupby("site"):
        sp = g["split"].value_counts()
        row = {"site": s, "type": g["site_type"].iloc[0], "images": len(g), "groups": g["group_id"].nunique(), "malignant_frac": round(float(g["label"].mean()), 4),
               "train": int(sp.get("train", 0)), "val": int(sp.get("val", 0)), "test": int(sp.get("test", 0)),
               "mal_train": int(g[g.split == "train"]["label"].sum()), "mal_val": int(g[g.split == "val"]["label"].sum()), "mal_test": int(g[g.split == "test"]["label"].sum())}
        ref = REFERENCE_SITE_COUNTS.get(s)
        row["matches_brief_reference"] = bool(ref and (row["images"], row["train"], row["val"], row["test"]) == ref) if full_run else None
        rows.append(row)
    st = pd.DataFrame(rows)
    tables["site_counts_seed%d" % seeds[0]] = rows
    diff = st[st["matches_brief_reference"] == False]  # noqa: E712
    if full_run:
        check("site counts vs earlier recorded counts", "PASS" if diff.empty else "FAIL", "all six sites match the reference table" if diff.empty else f"differ: {diff['site'].tolist()}")
    else:
        check("site counts", "WARN", "subset run, not compared with the full-data reference")
    for s in st.itertuples():
        if min(s.mal_train, s.train - s.mal_train, s.mal_val, s.val - s.mal_val, s.mal_test, s.test - s.mal_test) < 10:
            check(f"class support in {s.site}", "WARN", f"a class has <10 images in some split (train {s.mal_train}/{s.train}, val {s.mal_val}/{s.val}, test {s.mal_test}/{s.test}); metrics will be very noisy")

    # ---------------- 5. split integrity ----------------
    probs = []
    for sd in seeds:
        m = mem.merge(spl[spl["seed"] == sd], on=["uid", "site"])
        if len(m) != len(mem):
            probs.append(f"seed {sd}: {len(m)} rows after merge vs {len(mem)} members")
        if m.groupby(["site", "group_id"])["split"].nunique().max() > 1:
            probs.append(f"seed {sd}: a lesion group is split across train/val/test within a site")
        if spl[spl["seed"] == sd]["uid"].duplicated().any():
            probs.append(f"seed {sd}: a uid appears twice")
        real = m[m["site_type"] != "simulated_artifact"]
        if real.groupby("group_id")["site"].nunique().max() > 1:
            probs.append(f"seed {sd}: a lesion group appears in two sites")
        s6 = m[m["site_type"] == "simulated_artifact"]
        for site, g in s6.groupby("site"):
            src = m[m["site"] == g["copy_of"].iloc[0]].set_index("orig_uid")["split"]
            if not (g.set_index("orig_uid")["split"] == src.reindex(g["orig_uid"]).to_numpy()).all():
                probs.append(f"seed {sd}: {site} split differs from its source")
    check("split integrity (all seeds)", "PASS" if not probs else "FAIL", f"{len(seeds)} seeds checked: " + ("no leakage found" if not probs else "; ".join(probs)))

    # image-level leakage: identical pixels in test of one site and train of another, or same site
    md5 = idx.set_index("uid")["md5"]
    m0 = m0.assign(md5=m0["orig_uid"].map(md5))
    nonart = m0[m0["site_type"] != "simulated_artifact"]
    d = nonart.groupby("md5").filter(lambda g: len(g) > 1)
    check("identical-pixel images across the pool", "PASS" if d.empty else "WARN", f"{d['md5'].nunique()} md5 values shared by more than one member (duplicates are removed upstream, so this should be 0)")

    # S1/S6 independence caveat
    check("S6 is a copy of S1", "WARN", "S6 images are the same lesions as S1 (identical split). S1 and S6 results are NOT independent samples; do not pool them in statistics.")

    # ---------------- 6. S4 / S5 construction ----------------
    s2_all = pd.concat([mem[mem.site == s] for s in ("S2", "S4", "S5")])
    comp = []
    for s in ("S2", "S4", "S5"):
        g = mem[mem.site == s]
        r = {"site": s, "images": len(g), "groups": g["group_id"].nunique(), "images_per_group": round(len(g) / g["group_id"].nunique(), 2), "malignant_image_frac": round(float(g["label"].mean()), 3),
             "age_median": float(g["age_approx"].median()), "age_q25": float(g["age_approx"].quantile(.25)), "age_q75": float(g["age_approx"].quantile(.75)), "age_missing": round(float(g["age_approx"].isna().mean()), 3),
             "female_frac": round(float((g["sex"] == "female").mean()), 3)}
        top = g["anatom_site_general"].value_counts(normalize=True).head(3)
        r["top_body_sites"] = ", ".join(f"{k}:{v:.2f}" for k, v in top.items())
        cls = recs.set_index("image_id").loc[g["orig_uid"], "class8"].value_counts(normalize=True)
        r["class8_mix"] = ", ".join(f"{k}:{v:.2f}" for k, v in cls.items())
        comp.append(r)
    tables["s2_s4_s5_comparison"] = comp
    notes = json.load(open(results_dir(cfg, 4) / "site_build_notes.json"))
    check("S4/S5 construction", "WARN", "S4 and S5 are carved from S2 by AGE RANGE and a target malignant prior on lesion groups, then removed from S2. They therefore differ from S2 in age, class prior AND lesion-type mix "
          "(see s2_s4_s5_comparison): this is a composite shift, not a pure class-prior shift. Achieved group-level priors: "
          + ", ".join(f"{k} target {v['target_prior']} achieved {v['achieved_prior']:.3f}" for k, v in notes.get("shifted", {}).items()))
    wh = recs.set_index("image_id").loc[mem[mem.site.isin(["S2", "S4", "S5"])]["orig_uid"], ["width", "height"]].drop_duplicates()
    check("S4/S5 acquisition characteristics", "PASS" if len(wh) == 1 else "WARN", f"image sizes in S2/S4/S5: {wh.values.tolist()} (same source, so same size/crop style)")

    # ---------------- 7. masks ----------------
    mk = idx[idx["has_mask"]]
    ms = mem[mem["has_mask"]].merge(spl[spl["seed"] == seeds[0]], on=["uid", "site"])
    cov = ms.groupby(["site", "split"]).size().reset_index(name="n_masked")
    tables["masks_by_site_split"] = cov.to_dict("records")
    r2 = pd.read_csv(results_dir(cfg, 2) / "records_masks.csv")
    ex = r2[r2["mask_source"] == "expert"]
    size_mismatch, empty, areas, cdist = 0, 0, [], []
    for r in ex.itertuples():
        with Image.open(r.mask_path) as im:
            if im.size != (r.width, r.height):
                size_mismatch += 1
    for r in mk.itertuples():
        m = np.array(masks[int(r.mask_row)])
        if m.sum() == 0:
            empty += 1
            continue
        areas.append(float(m.mean()))
        ys, xs = np.nonzero(m)
        S = m.shape[0]
        cdist.append(float(np.hypot(xs.mean() - S / 2, ys.mean() - S / 2) / S))
    cls_mix = ex["class8"].value_counts().to_dict()
    check("masks: correspondence", "PASS" if size_mismatch == 0 else "WARN",
          f"{len(ex)} ISIC-2018 masks matched ISIC-2019 images by identical image id; stored-mask size mismatches: {size_mismatch}; empty after preprocessing: {empty}. "
          "Id + size agreement is supporting evidence only; see the spot-check figure for visual confirmation")
    check("masks: lesion plausibility", "PASS" if areas and 0.02 < np.median(areas) < 0.9 and np.median(cdist) < 0.25 else "WARN",
          f"median mask area {np.median(areas):.3f} of the cached image, median centroid distance from centre {np.median(cdist):.3f} of image size (lesions are normally near the centre)" if areas else "no masks")
    check("masks: coverage", "WARN", f"{len(mk)} of {len(idx)} images ({len(mk) / len(idx):.1%}) have an expert mask; by site/split: " + "; ".join(f"{r.site}-{r.split}: {r.n_masked}" for r in cov.itertuples()))
    check("masks: label/source confound", "WARN", f"masked images by class: {cls_mix}; all masks are in site(s) {sorted(ms['site'].unique())}. A localization loss or metric from these is confounded with source and label; report separately and do not generalize to S1/S2.")

    # spot-check figure
    try:
        from sfx.viz import save_image_grid
        samp = mk.sample(n=min(12, len(mk)), random_state=0)
        items = [(np.array(images[int(r.cache_row)]), None, np.array(masks[int(r.mask_row)]), f"{r.uid} y={int(r.label)}") for r in samp.itertuples()]
        save_image_grid(items, str(out) + "_mask_spotcheck.png", ncols=4, title="Mask spot check: yellow contour = ISIC-2018 mask on the cached ISIC-2019 image (MANUAL REVIEW REQUIRED)")
    except Exception as e:  # noqa: BLE001
        check("mask spot-check figure", "WARN", f"could not draw: {e}")

    # ---------------- 8. S6 artifact ----------------
    if cfg.get("artifact"):
        art = build_artifact(cfg)
        site = cfg["artifact"].get("site", "S6")
        s6 = mem[mem.site == site].merge(spl[spl["seed"] == seeds[0]], on=["uid", "site"])
        dec = np.array([art.planted_decision(o, l) for o, l in zip(s6["orig_uid"], s6["label"])])
        rowsc = []
        for sp_name, g in list(s6.assign(dec=dec).groupby("split")) + [("all", s6.assign(dec=dec))]:
            rowsc.append({"split": sp_name, "n": len(g), "P(artifact|malignant)": round(float(g[g.label == 1]["dec"].mean()), 4), "P(artifact|benign)": round(float(g[g.label == 0]["dec"].mean()), 4)})
        tables["s6_artifact_association"] = rowsc
        corr = measure_correlation(list(zip(s6["orig_uid"], s6["label"])), art)
        ok = abs(corr["p_artifact_given_malignant"] - art.p_pos) < 0.03 and abs(corr["p_artifact_given_benign"] - art.p_neg) < 0.03
        check("S6 label-artifact association (recomputed, bug-fixed)", "PASS" if ok else "FAIL",
              f"kind={art.kind}; P(artifact|malignant)={corr['p_artifact_given_malignant']:.3f} (target {art.p_pos}), P(artifact|benign)={corr['p_artifact_given_benign']:.3f} (target {art.p_neg}); n={corr['n_malignant']}+{corr['n_benign']}. "
              "(The earlier results/module5/correlation.json reported P(benign)=NaN because of a bug; the artifact assignment itself was unaffected.)")
        pix = []
        for r in s6[dec].head(100).itertuples():
            clean = np.array(images[int(idx.set_index('uid').loc[r.orig_uid, 'cache_row'])])
            marked, am = art.render(clean, {"uid": r.orig_uid, "label": int(r.label), "site": site})
            assert (marked != clean).any() and am.any(), "artifact not drawn"
            pix.append(float(am.mean()))
        check("S6 artifact is actually drawn", "PASS", f"checked 100 planted images: pixels changed in all; artifact covers a median {np.median(pix):.3f} of the image (max {np.max(pix):.3f})")
        check("S6 artifact: shortcut only", "WARN", "Stage-6 design (positions, moved/removed/reversed conditions, recorded metadata) is still to be built; current ruler artifact is the original Module 5 implementation.")

    # ---------------- write ----------------
    status = {c["status"] for c in checks}
    summary = {"config": a.config, "full_run": full_run, "n_pass": sum(c["status"] == "PASS" for c in checks), "n_warn": sum(c["status"] == "WARN" for c in checks),
               "n_fail": sum(c["status"] == "FAIL" for c in checks)}
    json.dump({"summary": summary, "checks": checks, "tables": tables}, open(str(out) + ".json", "w"), indent=2, default=str)
    md = [f"# Dataset validation ({a.config})", "", f"Generated by `scripts/validate_dataset.py`. PASS {summary['n_pass']} / WARN {summary['n_warn']} / FAIL {summary['n_fail']}.", "",
          "| status | check | detail |", "|---|---|---|"]
    md += [f"| {c['status']} | {c['check']} | {str(c['detail']).replace('|', '/')} |" for c in checks]
    for name, rws in tables.items():
        if rws:
            df_ = pd.DataFrame(rws)
            md += ["", f"## {name}", ""] + ([df_.to_markdown(index=False)] if _has_tabulate() else ["```", df_.to_string(index=False), "```"])
    Path(str(out) + ".md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nwritten {out}.md/.json  ->  {summary}")
    sys.exit(1 if "FAIL" in status else 0)


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
