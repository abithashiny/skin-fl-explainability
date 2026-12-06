"""Demo Grad-CAM pipeline: target selection, preprocessing of arbitrary uploads, warning logic, display alignment, real-checkpoint sanity."""
import base64
import glob
import io
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import app  # noqa: E402
from sfx.models.resnet import SkinNet  # noqa: E402
from sfx.xai.gradcam import grad_cam  # noqa: E402


def _decode(b64):
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def test_gradcam_targets_follow_requested_class():
    torch.manual_seed(0)
    m = SkinNet(pretrained=False).eval()
    x = torch.randn(2, 3, 64, 64)
    pred = m(x).argmax(1)
    for target, cls in (("malignant", 1), ("benign", 0)):
        sel = pred == cls
        if sel.any():                                           # 'pred' must equal the named target for images predicted as that class
            assert torch.allclose(grad_cam(m, x, None, "pred")[sel], grad_cam(m, x, None, target)[sel], atol=1e-6)
    assert not torch.allclose(grad_cam(m, x, None, "benign"), grad_cam(m, x, None, "malignant"))     # different classes -> different maps


def test_prep_handles_dimensions_modes_and_centre_crop():
    base = Image.new("RGB", (900, 300), (10, 10, 10))
    base.paste((250, 0, 0), (300, 0, 600, 300))                   # centre 300x300 square is red
    for im in (base, base.resize((300, 900)), base.resize((64, 64)), base.convert("RGBA"), base.convert("L"), base.resize((3000, 1000))):
        a = app.prep(im)
        assert a.shape == (128, 128, 3) and a.dtype == np.uint8
    a = app.prep(base)
    assert a[64, 64, 0] > 200 and a[64, 64, 1] < 30               # centre crop keeps the red centre; no black bars from the sides


def test_exif_orientation_applied():
    im = Image.new("RGB", (200, 100), (0, 0, 0))
    im.paste((255, 0, 0), (0, 0, 100, 100))                        # left half red
    exif = im.getexif()
    exif[0x0112] = 6                                               # rotate 90 clockwise when displayed
    b = io.BytesIO(); im.save(b, "JPEG", exif=exif, quality=100)
    a = app.prep(Image.open(io.BytesIO(b.getvalue())))
    assert a.shape == (128, 128, 3)
    assert a[:64, :, 0].mean() > a[64:, :, 0].mean() + 50          # after rotation the red part is on top


def test_map_stats_warnings():
    z = app.map_stats(np.zeros((128, 128)))
    assert z["blank"] and any("EMPTY" in w for w in z["warnings"])
    u = app.map_stats(np.ones((128, 128)))
    assert any("UNIFORM" in w for w in u["warnings"])
    e = np.zeros((128, 128)); e[:10, :] = 1; e[:, :10] = 1
    assert any("EDGE" in w for w in app.map_stats(e)["warnings"])
    c = np.zeros((128, 128)); c[50:78, 50:78] = 1
    assert app.map_stats(c)["warnings"] == [] and not app.map_stats(c)["blank"]
    reg = np.zeros((128, 128), bool); reg[:9, :] = True
    assert app.map_stats(e, reg)["mass_in_ruler_over_area"] > 1


def test_display_images_aligned_and_sized():
    h = np.zeros((128, 128)); h[10:30, 100:120] = 1.0              # hot spot top-right
    arr = np.full((128, 128, 3), 120, np.uint8)
    ov = np.asarray(_decode(app.overlay_png(arr, h)).convert("RGB")).astype(float)
    assert ov.shape == (256, 256, 3)
    diff = np.abs(ov - 120).sum(2)
    ys, xs = np.where(diff > 40)
    assert ys.min() >= 18 and ys.max() <= 62 and xs.min() >= 190 and xs.max() <= 242          # same location, scaled x2
    assert _decode(app.heat_png(h)).size == (256, 256) and _decode(app.heat_png(np.zeros((128, 128)))).size == (256, 256)
    base = np.asarray(_decode(app.overlay_png(arr, np.zeros((128, 128)))).convert("RGB"))
    assert np.abs(base.astype(int) - 120).max() <= 1                                            # empty map: image untouched


def test_ruler_is_deterministic_and_changes_only_ruler_pixels():
    arr = np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8)
    a1, m1 = app.add_ruler(arr); a2, m2 = app.add_ruler(arr)
    assert np.array_equal(a1, a2) and np.array_equal(m1, m2) and m1.any()
    assert np.array_equal(a1[~m1], arr[~m1])


CK = ROOT / "results_v1/runs/fedbn_seed0/models/client_S1.pt"


@pytest.mark.skipif(not CK.exists(), reason="checkpoint not available")
def test_real_checkpoint_predicted_class_map_is_valid_on_samples():
    files = sorted(glob.glob(str(ROOT / "ISIC2019/ISIC_2019_Training_Input/*.jpg")))[:200:25]
    if not files:
        pytest.skip("no sample images")
    m = app.load("results_v1/runs/fedbn_seed0/models/client_S1.pt")
    blank = 0
    for f in files:
        e = app.explain(m, app.prep(Image.open(f)), "pred")
        blank += e["stats"]["blank"]
        assert e["explained"] == e["pred"] and abs(e["explained_conf"] - max(e["p_benign"], e["p_malignant"])) < 1e-6
        assert not m.training                                                                    # evaluation mode is preserved
    assert blank == 0                                                                            # predicted-class map is not empty on these samples


def test_layer_helper_matches_reference_gradcam_and_layer3_differs():
    torch.manual_seed(1)
    m = SkinNet(pretrained=False).eval()
    x = torch.randn(1, 3, 128, 128)
    for cls, target in ((1, "malignant"), (0, "benign")):
        ref = grad_cam(m, x, None, target)
        mine = app.grad_cam_layer(m, x, cls, m.target_layer)
        assert torch.allclose(ref, mine, atol=1e-5)                       # same procedure as the project's reference at the study layer
    fine = app.grad_cam_layer(m, x, 1, m.layer3[-1])
    assert fine.shape == (1, 128, 128) and not torch.allclose(fine, grad_cam(m, x, None, "malignant"))
    assert not m.training


def test_explain_both_has_both_classes_and_rgba_layer_is_aligned():
    torch.manual_seed(2)
    m = SkinNet(pretrained=False).eval()
    arr = np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8)
    e = app.explain_both(m, arr, None, "layer4")
    assert set(e["maps"]) == {"benign", "malignant"} and abs(e["p_benign"] + e["p_malignant"] - 1) < 1e-5
    assert e["pred"] in ("benign", "malignant")
    h = np.zeros((128, 128)); h[10:30, 100:120] = 1.0
    rgba = np.asarray(_decode(app.layer_png(h)))
    assert rgba.shape == (256, 256, 4)
    ys, xs = np.where(rgba[..., 3] > 100)
    assert ys.min() >= 14 and ys.max() <= 66 and xs.min() >= 186 and xs.max() <= 246               # alpha sits where the map is, scaled x2
    assert rgba[..., 3][128:, :128].max() == 0                                                     # transparent elsewhere


def test_perfl_paths_results_and_graceful_missing():
    assert app.personalized_path("s6base", "fedper", "S2").endswith("results_v1/runs_s6client/fedper_seed0/models/client_S2.pt")
    assert app.personalized_path("s6aug", "fedbn", "S1").startswith("results_v3/runs_perfl_aug/fedbn_seed0")
    r = app.perfl_results()
    assert "available" in r and (r["available"] or "reason" in r)
    if r["available"]:                                              # schema the frontend relies on
        sd = next(iter(r["seeds"].values()))
        e = next(iter(sd["models"].values()))
        assert {"sites", "site_specificity", "cross_site_auc"} <= set(e) and set(e["sites"]) == {"S1", "S2", "S3"}
        assert {"clean", "ruler", "dP_signed", "flip_rate", "gradcam"} <= set(e["sites"]["S1"])
        assert r["selection"]["verdict"] in ("fedper", "fedbn", "inconclusive")


@pytest.mark.skipif(not (ROOT / "results_v3/runs_perfl_aug/fedper_seed0/models/client_S1.pt").exists(), reason="personalized AUG checkpoints not available")
def test_classify_with_aug_set_and_perfl_cams_use_same_image_and_ruler():
    files = sorted(glob.glob(str(ROOT / "ISIC2019/ISIC_2019_Training_Input/*.jpg")))[:1]
    arr = app.prep(Image.open(files[0]))
    d = app.classify(arr, "layer4", "s6aug")
    assert d["mset"] == "s6aug" and {p["site"] for p in d["personalized"]} == {"S1", "S2", "S3"} and all(p["available"] for p in d["personalized"])
    c = app.perfl_cams("S2")
    assert c["original"] == d["original"] and c["ruler"] == d["ruler"]                       # same image and same ruler as the Image Demo
    assert [m["variant"] for m in c["models"]] == ["baseline", "AUG", "baseline", "AUG"] and all(m["available"] for m in c["models"])
    m = next(p for p in d["personalized"] if p["site"] == "S2" and p["method"] == "FEDPER")
    a = next(x for x in c["models"] if x["family"] == "FEDPER" and x["variant"] == "AUG")
    assert abs(m["orig"]["p_malignant"] - a["orig"]["p_malignant"]) < 1e-6                    # identical model + image -> identical prediction


def test_sanitize_makes_nan_json_valid():
    import json
    out = app.jdump({"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": 2}})
    assert json.loads(out) == {"a": None, "b": [1.0, None], "c": {"d": 2}}
    assert "NaN" not in out and "Infinity" not in out
