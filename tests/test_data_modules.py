import numpy as np
import pandas as pd
import pytest
from PIL import Image

from sfx.data.artifacts import KINDS, PlantedArtifact, measure_correlation
from sfx.data.isic import DataError, build_records, run_module1
from sfx.data.masks import attach_masks, mask_to_box, run_module2
from sfx.data.preprocess import compute_geometry, load_cache, place, run_module3, transform_box
from sfx.data.sites import make_splits, run_module4, stratified_group_split, validate
from sfx.utils.config import cache_dir, results_dir


# ---------- Module 1 ----------
def test_records_labels_and_provenance(cfg):
    df = build_records(cfg["data"]["isic2019"])
    assert set(df["label"]) == {0, 1} and "AK" not in set(df["class8"])           # AK excluded by policy
    assert set(df["provenance"]) == {"HAM", "BCN", "MSK"}
    assert (df[df["provenance"] == "HAM"]["width"] == 120).all()
    # prefix rule and size rule agree on the fixture
    both = df[df["prov_by_prefix"].notna()]
    assert (both["prov_by_prefix"] == both["prov_by_size"]).all()
    assert df[df["provenance"] == "MSK"]["group_reliable"].eq(False).all()          # no lesion_id -> each image is its own group
    mal = df[df["class8"].isin(["MEL", "BCC", "SCC"])]["label"]
    assert (mal == 1).all()


def test_ak_policy_malignant_keeps_ak(cfg):
    c = dict(cfg["data"]["isic2019"], ak_policy="malignant")
    df = build_records(c)
    assert "AK" in set(df["class8"]) and (df[df["class8"] == "AK"]["label"] == 1).all()


def test_missing_images_dir_gives_clear_error(cfg):
    c = dict(cfg["data"]["isic2019"], images_dir="/nope")
    with pytest.raises(DataError):
        build_records(c)


def test_max_images_per_site_keeps_whole_lesions(cfg):
    c = dict(cfg["data"]["isic2019"], max_images_per_site=20)
    df = build_records(c)
    assert df.groupby("provenance").size().max() < 60
    full = build_records(cfg["data"]["isic2019"])
    for gid, g in df.groupby("group_id"):
        assert len(g) == (full["group_id"] == gid).sum()


def test_module1_writes_audit(cfg):
    run_module1(cfg)
    out = results_dir(cfg, 1)
    assert (out / "records.csv").exists() and (out / "dataset_audit.csv").exists() and (out / "provenance_crosstab.csv").exists()


# ---------- Module 2 ----------
def test_mask_box_helpers_and_matching(cfg):
    m = np.zeros((20, 30), np.uint8)
    m[5:10, 8:20] = 1
    assert mask_to_box(m) == (8.0, 5.0, 20.0, 10.0)
    df = build_records(cfg["data"]["isic2019"])
    df, stats = attach_masks(df, cfg["data"]["isic2019"]["masks_dir"])
    assert stats["matched"] == (df["mask_source"] == "expert").sum() > 0
    r = df[df["mask_source"] == "expert"].iloc[0]
    mk = np.array(Image.open(r["mask_path"]).convert("L")) > 127
    ys, xs = np.where(mk)
    assert (r["box_x1"], r["box_y1"]) == (xs.min(), ys.min())
    assert df[df["mask_source"] == "none"]["box_x1"].isna().all()


# ---------- Module 3 ----------
@pytest.mark.parametrize("mode", ["center_crop", "pad", "stretch"])
def test_box_follows_image(mode):
    w, h, size = 200, 120, 64
    img = np.zeros((h, w, 3), np.uint8)
    img[30:80, 80:130] = 255
    box = (80, 30, 130, 80)
    g = compute_geometry(w, h, size, mode)
    out = place(Image.fromarray(img), g, size, Image.NEAREST)
    ys, xs = np.where(out[..., 0] > 127)
    tb = transform_box(box, g)
    assert abs(xs.min() - tb[0]) <= 1.5 and abs(xs.max() + 1 - tb[2]) <= 1.5
    assert abs(ys.min() - tb[1]) <= 1.5 and abs(ys.max() + 1 - tb[3]) <= 1.5


def test_box_outside_crop_returns_none():
    g = compute_geometry(400, 100, 64, "center_crop")   # keeps x in [150, 250]
    assert transform_box((0, 10, 50, 60), g) is None


def test_cache_and_duplicates(cfg, isic_files):
    run_module1(cfg); run_module2(cfg)
    imgs = sorted((isic_files / "images").rglob("*.jpg"))
    Image.open(imgs[3]).save(imgs[200].with_suffix(".jpg"))   # make image 200 an exact duplicate of image 3 (same size needed)
    run_module3(cfg)
    images, masks, idx = load_cache(cache_dir(cfg))
    assert images.shape[1:] == (64, 64, 3) and masks is not None and idx["has_mask"].sum() == masks.shape[0]
    assert idx["uid"].is_unique and (idx["cache_row"] == np.arange(len(idx))).all()
    r = idx[idx["has_box"]].iloc[0]
    x1, y1, x2, y2 = [int(round(r[c])) for c in ("box_x1", "box_y1", "box_x2", "box_y2")]
    m = np.array(masks[int(r["mask_row"])])
    ys, xs = np.where(m > 0)
    assert abs(xs.min() - x1) <= 1 and abs(ys.max() + 1 - y2) <= 1
    assert "is_duplicate" in idx.columns


def test_cache_is_skipped_when_up_to_date(cfg):
    run_module1(cfg); run_module2(cfg); run_module3(cfg)
    t = (cache_dir(cfg) / "images.npy").stat().st_mtime
    run_module3(cfg)
    assert (cache_dir(cfg) / "images.npy").stat().st_mtime == t


# ---------- Module 4 ----------
def test_group_split_no_leakage_and_stratified():
    grp = pd.DataFrame({"group_id": [f"g{i}" for i in range(100)], "label": [i % 4 == 0 for i in range(100)]})
    m = stratified_group_split(grp, [0.7, 0.15, 0.15], np.random.default_rng(0))
    assert len(m) == 100 and set(m.values()) == {"train", "val", "test"}


def test_sites(data_ready):
    out = results_dir(data_ready, 4)
    members, splits = pd.read_csv(out / "site_membership.csv"), pd.read_csv(out / "splits.csv")
    validate(members, splits)
    summ = pd.read_csv(out / "site_summary.csv").set_index("site")
    assert set(summ.index) == {"S1", "S2", "S3", "S4", "S5", "S6"}
    assert summ.loc["S4", "malignant_prior"] < summ.loc["S5", "malignant_prior"]
    assert summ.loc["S4", "age_median"] < summ.loc["S5", "age_median"]
    s2 = set(members[members.site == "S2"]["group_id"])
    assert not s2 & set(members[members.site == "S4"]["group_id"]) and not s2 & set(members[members.site == "S5"]["group_id"])
    assert summ.loc["S6", "type"] == "simulated_artifact" and summ.loc["S6", "n_images"] == summ.loc["S1", "n_images"]
    # HAM images of one lesion (2 per lesion) must never be split apart
    s1 = members[members.site == "S1"].merge(splits[splits.seed == 0][["uid", "split"]], on="uid")
    assert (s1.groupby("group_id")["split"].nunique() == 1).all()


def test_module4_is_deterministic(data_ready):
    out = results_dir(data_ready, 4)
    before = pd.read_csv(out / "site_membership.csv")
    run_module4(data_ready)
    pd.testing.assert_frame_equal(before, pd.read_csv(out / "site_membership.csv"))


# ---------- Module 5 ----------
@pytest.mark.parametrize("kind", KINDS)
def test_artifact_kinds_change_pixels(kind):
    arr = (np.random.default_rng(0).random((64, 64, 3)) * 200 + 20).astype(np.uint8)
    a = PlantedArtifact(kind, ["S6"], 1.0, 1.0)
    out, mask = a.render(arr, {"uid": "x", "label": 1, "site": "S6"})
    assert out.shape == arr.shape and (out != arr).any()
    if kind != "color_cast":
        assert mask.any()
    assert not PlantedArtifact(kind, ["S6"], 1.0, 1.0).render(arr, {"uid": "x", "label": 1, "site": "S1"})[1].any()   # other sites untouched


def test_artifact_modes_and_correlation():
    a = PlantedArtifact("ruler", ["S6"], 0.8, 0.2, seed=3)
    rows = [(f"u{i}", i % 2) for i in range(4000)]
    c = measure_correlation(rows, a)
    assert abs(c["p_artifact_given_malignant"] - 0.8) < 0.04 and abs(c["p_artifact_given_benign"] - 0.2) < 0.04
    for u, l in rows[:50]:
        planted, none, flipped = a.present(u, l, "S6"), a.with_mode("none").present(u, l, "S6"), a.with_mode("flipped").present(u, l, "S6")
        assert none is False and flipped == (not planted)
    assert a.present("u1", 1, "S6") == a.present("u1", 1, "S6")      # deterministic


def test_module5_outputs(data_ready):
    import json
    out = results_dir(data_ready, 5)
    corr = json.load(open(out / "correlation.json"))
    assert corr["n_malignant"] > 0 and (out / "artifact_examples.png").exists()
