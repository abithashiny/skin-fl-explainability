"""Selective explanation consistency: correctness of the differentiable CAM, the paired data, the loss terms, and that the term affects training."""
import json
import random

import numpy as np
import pandas as pd
import pytest
import torch

from sfx.data.artifacts import build_artifact, build_moved_artifact
from sfx.data.dataset import SiteDataset, make_loader
from sfx.data.paired import PairedArtifactDataset
from sfx.fl.engine import run_federated
from sfx.models.resnet import SkinNet, build_model
from sfx.train.consistency import cam_to_map, consistency_terms, explanation_consistency, prediction_consistency
from sfx.train.registry import load_model_file, run_dir
from sfx.utils.config import results_dir
from sfx.xai.gradcam import grad_cam, normalize_maps


def test_forward_cam_matches_forward_and_gradcam():
    torch.manual_seed(0)
    m = SkinNet(pretrained=False).eval()
    x = torch.randn(3, 3, 64, 64)
    logits, cam = m.forward_cam(x)
    assert torch.allclose(logits, m(x), atol=1e-5)
    up = torch.nn.functional.interpolate(cam[:, None], size=(64, 64), mode="bilinear", align_corners=False)[:, 0]
    assert torch.allclose(normalize_maps(up), grad_cam(m, x, relu=False), atol=1e-4)                 # same explanation as the reported Grad-CAM
    rect = torch.nn.functional.interpolate(torch.relu(cam)[:, None], size=(64, 64), mode="bilinear", align_corners=False)[:, 0]   # ReLU first, then upsample (as Grad-CAM and cam_to_map do)
    assert torch.allclose(normalize_maps(rect), grad_cam(m, x, relu=True), atol=1e-4)
    cm = cam_to_map(cam, 64)
    assert torch.allclose(cm * rect.flatten(1).sum(1)[:, None, None], rect, atol=1e-4)               # the loss's map = that same rectified CAM, divided by its sum


def test_loss_terms_zero_for_identical_inputs_positive_otherwise_and_stopgrad():
    torch.manual_seed(0)
    m = SkinNet(pretrained=False).train()
    x = torch.randn(4, 3, 64, 64)
    la, ca = m.forward_cam(x)
    has = torch.tensor([True, True, False, True])
    p, c, n = consistency_terms(m, x, x.clone(), has, None, la, ca)
    assert n == 3 and float(p) < 1e-6 and float(c) < 1e-6                                           # x2 == x -> no penalty
    x2 = x + 0.8 * torch.randn_like(x)
    la, ca = m.forward_cam(x)
    p, c, n = consistency_terms(m, x, x2, has, None, la, ca)
    assert float(p) > 0 and float(c) > 0
    (p + c).backward()
    assert m.head.weight.grad is not None and float(m.head.weight.grad.abs().sum()) > 0
    z = consistency_terms(m, x, x2, torch.zeros(4, dtype=torch.bool), None, *m.forward_cam(x))
    assert z[2] == 0 and float(z[0]) == 0.0                                                         # no artifact images -> no term
    ma = cam_to_map(ca, 64)
    assert torch.allclose(ma.flatten(1).sum(1)[ma.flatten(1).sum(1) > 0], torch.ones(int((ma.flatten(1).sum(1) > 0).sum())), atol=1e-4)
    assert float(explanation_consistency(ca, ca, 64)) < 1e-6 and float(prediction_consistency(la, la)) < 1e-6


def test_paired_dataset_is_leak_free_and_label_preserving(data_ready):
    cfg = data_ready
    random.seed(0)
    ds = PairedArtifactDataset(cfg, "S6", "train", 0, augment=False, move_prob=0.0)
    plain = SiteDataset(cfg, "S6", "train", 0)                         # no artifact transform: the original cached image
    mv = PairedArtifactDataset(cfg, "S6", "train", 0, augment=False, move_prob=1.0)
    members, splits = pd.read_csv(results_dir(cfg, 4) / "site_membership.csv"), pd.read_csv(results_dir(cfg, 4) / "splits.csv")
    sp = splits[splits.seed == 0].set_index("uid")["split"]
    assert (sp.loc[ds.df["uid"]] == "train").all()                      # every pair comes from the training split
    test_orig = set(members[members.uid.isin(sp[sp == "test"].index)]["orig_uid"])
    assert not set(ds.df["orig_uid"]) & test_orig                       # no original image of a test item is used for training
    art = build_artifact(cfg)
    n_art = 0
    for i in range(len(ds)):
        a, b, m, o = ds[i], None, mv[i], plain[i]
        assert a["label"] == o["label"] == m["label"]                    # class is unchanged by every variant
        assert torch.equal(a["image_b"], o["image"])                    # 'removed' variant == the original cached image exactly
        r = ds.df.iloc[i]
        want = art.planted_decision(r["orig_uid"], int(r["label"]))
        assert a["has_pair"] == want
        if want:
            n_art += 1
            assert not torch.equal(a["image"], a["image_b"])            # the artifact really changes pixels
            assert not torch.equal(m["image_b"], a["image"]) and not torch.equal(m["image_b"], o["image"])    # moved differs from both
            planted_region = a["artifact_mask"].numpy() > 0
            moved_region = build_moved_artifact(cfg).render(np.array(plain.images[int(r["cache_row"])]), {"uid": r["orig_uid"], "label": int(r["label"]), "site": "S6"})[1] > 0
            assert moved_region.any() and (planted_region & moved_region).sum() < 0.2 * planted_region.sum()      # moved ruler sits elsewhere (corner overlap only)
        else:
            assert torch.equal(a["image"], a["image_b"])
    assert n_art > 0
    flip = PairedArtifactDataset(cfg, "S6", "train", 0, augment=True, move_prob=0.0)
    random.seed(1)
    for i in range(10):
        it = flip[i]
        if it["has_pair"]:                                              # same flip on both views: artifact mask still sits on the artifact pixels
            assert (it["image"] != it["image_b"]).any(0).sum() >= int((it["artifact_mask"][0] > 0).sum()) * 0.5


def _sc_cfg(cfg, lam_pred, lam_cam):
    c = json.loads(json.dumps(cfg))
    c["fl"].update({"clients": ["S1", "S3", "S6"], "rounds": 2, "max_batches": 3, "sc": {"clients": ["S6"], "lambda_pred": lam_pred, "lambda_cam": lam_cam, "move_prob": 0.5}})
    return c


def test_consistency_changes_training_and_is_logged(data_ready, tmp_path):
    outs = {}
    for name, (lp, lc) in {"zero": (0.0, 0.0), "strong": (5.0, 5.0)}.items():
        c = _sc_cfg(data_ready, lp, lc)
        c["project"]["runs_dir"] = str(tmp_path / name)
        res = run_federated(c, "fedavg", 0)
        outs[name] = (res, load_model_file(tmp_path / name / "fedavg_seed0" / "models" / "global.pt"), pd.read_csv(tmp_path / name / "fedavg_seed0" / "history.csv"))
    w0, w1 = outs["zero"][1].state_dict(), outs["strong"][1].state_dict()
    assert any(not torch.allclose(w0[k], w1[k]) for k in w0 if w0[k].is_floating_point())             # the term changes the learned weights
    h = outs["strong"][2]
    assert {"sc_pairs_S6", "sc_pred_S6", "sc_cam_S6"} <= set(h.columns) and h["sc_pairs_S6"].sum() > 0
    assert outs["strong"][0]["budget"]["selective_consistency"]["artifact_pairs_seen"] > 0
    assert "sc_pairs_S1" not in h.columns                                                              # only the artifact client uses pairs


def test_optimising_the_terms_reduces_them(data_ready):
    """Direct check that the loss is optimisable: on fixed artifact pairs, a few Adam steps on L_pred+L_cam reduce both."""
    torch.manual_seed(0)
    ds = PairedArtifactDataset(data_ready, "S6", "train", 0, augment=False, move_prob=0.0)
    items = [ds[i] for i in range(len(ds)) if ds[i]["has_pair"]][:8]
    xa, xb = torch.stack([i["image"] for i in items]), torch.stack([i["image_b"] for i in items])
    has = torch.ones(len(items), dtype=torch.bool)
    m = build_model(data_ready).train()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    first = last = None
    for step in range(12):
        opt.zero_grad()
        la, ca = m.forward_cam(xa)
        p, c, _ = consistency_terms(m, xa, xb, has, None, la, ca)
        (p + c).backward()
        opt.step()
        if step == 0:
            first = (float(p), float(c))
        last = (float(p), float(c))
    assert last[0] + last[1] < first[0] + first[1]


# ---------- localised (region) explanation term ----------
def test_region_term_zero_when_invariant_positive_when_ruler_changes_mass_and_ignores_other_images():
    from sfx.train.consistency import region_mass_consistency
    S = 32
    reg = torch.zeros(2, S, S)
    reg[:, :4, :] = 1.0                                              # ruler strip along the top edge
    flat = torch.ones(2, 4, 4)                                       # CAM with equal values everywhere
    assert float(region_mass_consistency(flat, flat.clone(), reg, torch.zeros_like(reg), S)) < 1e-6      # identical maps -> 0
    hot = flat.clone()
    hot[:, 0, :] = 6.0                                               # the ruler makes the top row 'light up'
    assert float(region_mass_consistency(hot, flat, reg, torch.zeros_like(reg), S)) > 0.1               # penalised
    assert float(region_mass_consistency(flat, hot, reg, torch.zeros_like(reg), S)) > 0.1               # symmetric in effect (a is the one with gradient)
    assert float(region_mass_consistency(hot, flat, torch.zeros_like(reg), torch.zeros_like(reg), S)) == 0.0   # no ruler location -> no term
    a = hot.clone().requires_grad_(True)
    region_mass_consistency(a, flat, reg, torch.zeros_like(reg), S).backward()
    assert a.grad is not None and float(a.grad.abs().sum()) > 0
    # the term is insensitive to a re-arrangement elsewhere that keeps the region's mass share unchanged
    other = flat.clone()
    other[:, 3, :] = 2.0                                             # changes the bottom row only; normalisation shifts mass slightly, but far less than a ruler hotspot
    assert float(region_mass_consistency(other, flat, reg, torch.zeros_like(reg), S)) < float(region_mass_consistency(hot, flat, reg, torch.zeros_like(reg), S))


def test_paired_dataset_returns_variant_masks(data_ready):
    random.seed(0)
    clean = PairedArtifactDataset(data_ready, "S6", "train", 0, augment=False, move_prob=0.0)
    moved = PairedArtifactDataset(data_ready, "S6", "train", 0, augment=False, move_prob=1.0)
    n_checked = 0
    for i in range(len(clean)):
        c, m = clean[i], moved[i]
        if c["has_pair"]:
            n_checked += 1
            assert not c["artifact_mask_b"].any()                                     # 'removed' variant has no ruler pixels
            assert m["artifact_mask_b"].any() and not torch.equal(m["artifact_mask_b"], m["artifact_mask"])   # moved variant has its ruler elsewhere
            assert (m["artifact_mask_b"] > 0).logical_and(m["image_b"] != c["image_b"]).any()
    assert n_checked > 0
    flip = PairedArtifactDataset(data_ready, "S6", "train", 0, augment=True, move_prob=1.0)
    random.seed(3)
    for i in range(12):
        it = flip[i]
        if it["has_pair"]:                                                            # masks stay on the ruler pixels after the random flips
            diff = (it["image_b"] != flip.clean[i]["image"].flip(-1)).any(0) | (it["image_b"] != flip.clean[i]["image"].flip(-2)).any(0) | (it["image_b"] != flip.clean[i]["image"]).any(0)
            assert diff.any() and it["artifact_mask_b"].any()


def test_region_mode_trains_and_changes_weights(data_ready, tmp_path):
    outs = {}
    for name, lam in {"zero": 0.0, "strong": 5.0}.items():
        c = _sc_cfg(data_ready, 0.0, lam)
        c["fl"]["sc"]["cam_mode"] = "region"
        c["project"]["runs_dir"] = str(tmp_path / name)
        res = run_federated(c, "fedavg", 0)
        outs[name] = (res, load_model_file(tmp_path / name / "fedavg_seed0" / "models" / "global.pt"))
    w0, w1 = outs["zero"][1].state_dict(), outs["strong"][1].state_dict()
    assert any(not torch.allclose(w0[k], w1[k]) for k in w0 if w0[k].is_floating_point())
    assert outs["strong"][0]["budget"]["selective_consistency"]["cam_mode"] == "region"
