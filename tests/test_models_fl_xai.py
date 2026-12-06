import json

import numpy as np
import pandas as pd
import pytest
import torch

from sfx.data.artifacts import PlantedArtifact
from sfx.data.dataset import SiteDataset, make_loader, site_names
from sfx.fl.core import aggregate, shared_keys
from sfx.fl.engine import run_federated
from sfx.metrics.prediction import compute_metrics, expected_calibration_error
from sfx.models.resnet import SkinNet, build_model
from sfx.train.registry import load_site_model, run_dir
from sfx.train.setups import run_central, run_local
from sfx.train.trainer import class_weights, evaluate, train_one_epoch
from sfx.utils.config import results_dir
from sfx.xai.gradcam import grad_cam, normalize_maps
from sfx.xai.ig import integrated_gradients
from sfx.xai.probe import build_probe_set, run_module10, spearman_flat


# ---------- dataset ----------
def test_site_dataset_item(data_ready):
    ds = SiteDataset(data_ready, "S1", "train", 0)
    it = ds[0]
    assert it["image"].shape == (3, 64, 64) and it["image"].dtype == torch.float32 and it["site_idx"] == site_names(data_ready).index("S1")
    batch = next(iter(make_loader(ds, 4)))
    assert batch["image"].shape == (4, 3, 64, 64) and batch["box_mask"].shape == (4, 1, 64, 64)


def test_augmentation_keeps_box_and_mask_aligned(data_ready):
    import random
    ds = SiteDataset(data_ready, "S1", "train", 0, augment=True)
    idx = [i for i in range(len(ds)) if ds.index.loc[int(ds.df.iloc[i]["cache_row"]), "has_mask"]][:6]
    assert idx, "fixture should contain masked images in S1"
    for seed in range(8):
        random.seed(seed)
        for i in idx:
            it = ds[i]
            ys, xs = np.where(it["mask"][0].numpy() > 0)
            b = it["box"].numpy()
            assert abs(xs.min() - b[0]) <= 1 and abs(xs.max() + 1 - b[2]) <= 1 and abs(ys.min() - b[1]) <= 1 and abs(ys.max() + 1 - b[3]) <= 1


def test_artifact_only_on_s6(data_ready):
    art = PlantedArtifact("ruler", ["S6"], 1.0, 1.0)
    a = SiteDataset(data_ready, "S6", "test", 0, transform=art)
    b = SiteDataset(data_ready, "S1", "test", 0, transform=art)
    assert a[0]["artifact_mask"].sum() > 0 and b[0]["artifact_mask"].sum() == 0
    assert SiteDataset(data_ready, "S6", "test", 0)[0]["artifact_mask"].sum() == 0


# ---------- metrics / model ----------
def test_metrics():
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert m["auc"] == 1.0 and m["sensitivity"] == 1.0 and m["specificity"] == 1.0
    assert np.isnan(compute_metrics([1, 1], [0.7, 0.8])["auc"])
    assert expected_calibration_error(np.array([1, 1, 0, 0]), np.array([1.0, 1.0, 0.0, 0.0])) == 0.0


def test_model_variants_and_param_names():
    m = SkinNet(pretrained=False)
    assert m(torch.randn(2, 3, 64, 64)).shape == (2, 2)
    c = SkinNet(pretrained=False, n_sites=3, site_dim=4)
    assert c(torch.randn(2, 3, 64, 64), torch.tensor([0, 2])).shape == (2, 2)
    with pytest.raises(ValueError):
        c(torch.randn(2, 3, 64, 64))
    assert any(k.startswith("head.") for k in m.state_dict())


def test_class_weights_favor_rare_class():
    w = class_weights([0] * 90 + [1] * 10, "cpu")
    assert w[1] > w[0]


# ---------- Module 6 / 7 ----------
def test_local_training_saves_model_and_metrics(data_ready):
    res = run_local(data_ready, "S1", 0)
    d = run_dir(data_ready, "local", 0, create=False)
    assert (d / "models" / "local_S1.pt").exists() and (d / "metrics.json").exists()
    assert set(res["test_by_site"]) >= {"S1", "S2", "S6"} and "artifact_reliance" in res
    m = load_site_model(data_ready, "local", 0, "S1")
    assert isinstance(m, SkinNet)


def test_central_and_site_conditioned(data_ready):
    r1 = run_central(data_ready, 0)
    r2 = run_central(data_ready, 0, site_conditioned=True)
    assert r1["setup"] == "central" and r2["setup"] == "site_conditioned"
    m = load_site_model(data_ready, "site_conditioned", 0, "S2")
    assert m.n_sites == len(site_names(data_ready))


def test_model_learns_on_a_clear_signal(data_ready):
    """The fixture lesions differ strongly (dark and large = malignant). With a few epochs the central model should beat chance."""
    cfg = json.loads(json.dumps(data_ready))
    cfg["train"].update({"epochs": 6, "max_batches": None, "lr": 1e-3, "patience": 6})
    res = run_central(cfg, 0)
    aucs = [m["auc"] for m in res["test_by_site"].values() if not np.isnan(m["auc"])]
    assert np.mean(aucs) > 0.7


def test_prox_term_pulls_towards_reference(data_ready):
    ds = SiteDataset(data_ready, "S1", "train", 0)
    loader = make_loader(ds, 8, True)
    torch.manual_seed(0)
    model = build_model(data_ready)
    ref = {n: p.detach().clone() + 1.0 for n, p in model.named_parameters()}       # reference far away
    start = sum(((p - ref[n]) ** 2).sum().item() for n, p in model.named_parameters())
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    train_one_epoch(model, loader, opt, torch.device("cpu"), prox_ref=ref, prox_mu=50.0, max_batches=3)
    end = sum(((p - ref[n]) ** 2).sum().item() for n, p in model.named_parameters())
    assert end < start


# ---------- Modules 8 / 9 ----------
def test_shared_keys_per_method():
    m = SkinNet(pretrained=False)
    allk = set(m.state_dict())
    assert set(shared_keys(m, "fedavg")) == allk == set(shared_keys(m, "ditto"))
    per = set(shared_keys(m, "fedper"))
    assert not any(k.startswith("head.") for k in per) and "conv1.weight" in per
    bn = set(shared_keys(m, "fedbn"))
    assert "conv1.weight" in bn and "head.weight" in bn
    assert not any(("bn" in k or "downsample.1" in k) for k in bn)


def test_aggregate_weighted_average():
    a = {"w": torch.tensor([0.0, 0.0]), "n": torch.tensor(5)}
    b = {"w": torch.tensor([4.0, 8.0]), "n": torch.tensor(9)}
    out = aggregate([a, b], [1, 3], ["w", "n"])
    assert torch.allclose(out["w"], torch.tensor([3.0, 6.0])) and int(out["n"]) == 5


@pytest.mark.parametrize("method", ["fedavg", "fedper", "fedbn", "ditto"])
def test_federated_methods_run(data_ready, method):
    res = run_federated(data_ready, method, 0)
    d = run_dir(data_ready, method, 0, create=False)
    assert (d / "models" / "global.pt").exists() and (d / "history.csv").exists()
    assert set(res["by_client"]) == {"S1", "S2", "S3"}
    if method != "fedavg":
        assert (d / "models" / "client_S1.pt").exists()


def test_personal_parts_differ_and_shared_parts_agree(data_ready):
    run_federated(data_ready, "fedper", 0)
    a, b = load_site_model(data_ready, "fedper", 0, "S1"), load_site_model(data_ready, "fedper", 0, "S2")
    assert torch.allclose(a.conv1.weight, b.conv1.weight)                      # shared backbone identical
    assert not torch.allclose(a.head.weight, b.head.weight)                    # personal heads differ
    run_federated(data_ready, "fedbn", 0)
    a, b = load_site_model(data_ready, "fedbn", 0, "S1"), load_site_model(data_ready, "fedbn", 0, "S2")
    assert torch.allclose(a.conv1.weight, b.conv1.weight) and torch.allclose(a.head.weight, b.head.weight)
    assert not torch.allclose(a.bn1.running_mean, b.bn1.running_mean)          # personal BatchNorm statistics differ


# ---------- Module 10 ----------
def test_gradcam_and_ig_shapes_and_range():
    torch.manual_seed(0)
    m = SkinNet(pretrained=False).eval()
    x = torch.randn(3, 3, 64, 64)
    for h in (grad_cam(m, x), integrated_gradients(m, x, steps=4)):
        assert h.shape == (3, 64, 64) and float(h.min()) >= 0 and float(h.max()) <= 1 + 1e-6
    assert grad_cam(m, x, target="pred").shape == (3, 64, 64)


def test_gradcam_reacts_to_where_the_evidence_is():
    """Put a bright patch in one corner and train the head to use it: the heatmap must concentrate there."""
    torch.manual_seed(0)
    m = SkinNet(pretrained=False)
    xs, ys = [], []
    for i in range(48):
        x = torch.randn(3, 64, 64) * 0.1
        if i % 2:
            x[:, 4:28, 4:28] += 3.0
        xs.append(x); ys.append(i % 2)
    X, Y = torch.stack(xs), torch.tensor(ys)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    m.train()
    for _ in range(40):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(m(X), Y).backward()
        opt.step()
    m.eval()
    h = grad_cam(m, X[1::2][:8])
    inside, outside = h[:, :32, :32].mean(), h[:, 32:, 32:].mean()
    assert inside > outside


def test_normalize_maps_constant_is_zero():
    assert float(normalize_maps(torch.ones(2, 8, 8)).sum()) == 0.0


def test_spearman_identity():
    a = np.random.default_rng(0).random((8, 8))
    assert spearman_flat(a, a) == pytest.approx(1.0)


def test_probe_set_is_fixed_and_stratified(data_ready):
    p1, p2 = build_probe_set(data_ready, 0, 2), build_probe_set(data_ready, 0, 2)
    pd.testing.assert_frame_equal(p1, p2)
    assert p1.groupby(["site", "label"]).size().max() <= 2 and set(p1["site"]) >= {"S1", "S6"}


def test_module10_end_to_end(data_ready):
    run_federated(data_ready, "fedbn", 0)
    s = run_module10(data_ready, "fedbn", 0)
    out = results_dir(data_ready, 10) / "fedbn_seed0"
    for f in ("probe_set.csv", "heatmaps_gradcam.npz", "heatmaps_ig.npz", "probe_predictions.csv", "overlay_gradcam.png", "summary.json"):
        assert (out / f).exists(), f
    z = np.load(out / "heatmaps_gradcam.npz", allow_pickle=True)
    probe = pd.read_csv(out / "probe_set.csv")
    assert set(s["tags"]) == {"S1", "S2", "S3"} and z["S1"].shape == (len(probe), 64, 64)
    assert s["randomization_check"]["mean_spearman_trained_vs_random"] < 0.99


def test_module10_site_conditioned_uses_site_embedding(data_ready):
    run_central(data_ready, 0, site_conditioned=True)
    run_module10(data_ready, "site_conditioned", 0, methods=("gradcam",))
    z = np.load(results_dir(data_ready, 10) / "site_conditioned_seed0" / "heatmaps_gradcam.npz", allow_pickle=True)
    assert {"S1", "S2", "S3"} <= set(z.files)
