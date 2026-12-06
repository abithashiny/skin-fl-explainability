"""Second study: BN-safe reference pass, decorrelating augmentation, decoupled training seed."""
import json

import numpy as np
import pytest
import torch

from sfx.data.artifacts import build_artifact, measure_correlation
from sfx.fl.engine import run_federated
from sfx.models.resnet import SkinNet
from sfx.train.consistency import consistency_terms, frozen_bn_statistics
from sfx.train.registry import load_model_file


def _bn_stats(m):
    return [t.clone() for n, t in m.state_dict().items() if n.endswith("running_mean") or n.endswith("running_var")]


def test_frozen_bn_statistics_blocks_running_stat_updates_but_not_normalisation():
    torch.manual_seed(0)
    m = SkinNet(pretrained=False).train()
    x = torch.randn(6, 3, 64, 64) * 2 + 1
    before = _bn_stats(m)
    with frozen_bn_statistics(m):
        out_frozen = m(x)
    assert all(torch.equal(a, b) for a, b in zip(before, _bn_stats(m)))              # nothing changed
    m2 = SkinNet(pretrained=False).train()
    m2.load_state_dict(m.state_dict())
    out_plain = m2(x)
    assert torch.allclose(out_frozen, out_plain, atol=1e-5)                          # same output: batch statistics are still used
    assert any(not torch.equal(a, b) for a, b in zip(before, _bn_stats(m2)))         # outside the context the statistics DO move
    assert all(mod.momentum == 0.1 for mod in m.modules() if isinstance(mod, torch.nn.BatchNorm2d))   # momentum restored


def test_consistency_terms_bn_safe_flag_keeps_statistics_fixed():
    torch.manual_seed(0)
    m = SkinNet(pretrained=False).train()
    x, x2 = torch.randn(4, 3, 64, 64), torch.randn(4, 3, 64, 64)
    la, ca = m.forward_cam(x)
    snap = _bn_stats(m)
    consistency_terms(m, x, x2, torch.ones(4, dtype=torch.bool), None, la, ca, bn_safe=True)
    assert all(torch.equal(a, b) for a, b in zip(snap, _bn_stats(m)))
    consistency_terms(m, x, x2, torch.ones(4, dtype=torch.bool), None, la, ca, bn_safe=False)
    assert any(not torch.equal(a, b) for a, b in zip(snap, _bn_stats(m)))


def test_decorrelated_training_artifact_has_no_label_association(data_ready):
    cfg = data_ready
    planted = build_artifact(cfg)
    dec = build_artifact({**cfg, "artifact": {**cfg["artifact"], "p_malignant": 0.5, "p_benign": 0.5}})
    rows = [(f"u{i}", i % 2) for i in range(4000)]
    cp, cd = measure_correlation(rows, planted), measure_correlation(rows, dec)
    assert cp["p_artifact_given_malignant"] - cp["p_artifact_given_benign"] > 0.5
    assert abs(cd["p_artifact_given_malignant"] - cd["p_artifact_given_benign"]) < 0.05 and 0.45 < cd["p_artifact_given_benign"] < 0.55


def _fl_cfg(cfg, tmp, **fl):
    c = json.loads(json.dumps(cfg))
    c["fl"].update({"clients": ["S1", "S3", "S6"], "rounds": 2, "max_batches": 3, **fl})
    c["project"]["runs_dir"] = str(tmp)
    return c


def test_decorrelating_augmentation_is_recorded_and_changes_training(data_ready, tmp_path):
    base = run_federated(_fl_cfg(data_ready, tmp_path / "a"), "fedavg", 0)
    aug = run_federated(_fl_cfg(data_ready, tmp_path / "b", train_artifact={"clients": ["S6"], "p_malignant": 0.5, "p_benign": 0.5}), "fedavg", 0)
    assert aug["budget"]["decorrelating_augmentation"]["clients"] == ["S6"] and base["budget"]["decorrelating_augmentation"] is None
    w0, w1 = (load_model_file(tmp_path / d / "fedavg_seed0" / "models" / "global.pt").state_dict() for d in ("a", "b"))
    assert any(not torch.allclose(w0[k], w1[k]) for k in w0 if w0[k].is_floating_point())


def test_train_seed_decouples_training_from_split(data_ready, tmp_path):
    same1 = run_federated(_fl_cfg(data_ready, tmp_path / "s1", train_seed=5), "fedavg", 0)
    same2 = run_federated(_fl_cfg(data_ready, tmp_path / "s2", train_seed=5), "fedavg", 0)
    other = run_federated(_fl_cfg(data_ready, tmp_path / "s3", train_seed=6), "fedavg", 0)
    w = {k: load_model_file(tmp_path / k / "fedavg_seed0" / "models" / "global.pt").state_dict() for k in ("s1", "s2", "s3")}
    fl = [k for k in w["s1"] if w["s1"][k].is_floating_point()]
    assert all(torch.allclose(w["s1"][k], w["s2"][k], atol=1e-5) for k in fl)                      # same training seed -> same model
    assert any(not torch.allclose(w["s1"][k], w["s3"][k], atol=1e-5) for k in fl)                  # different training seed -> different model
    assert same1["by_client"]["S1"]["test_by_site"]["S1"]["n"] == other["by_client"]["S1"]["test_by_site"]["S1"]["n"]   # ... evaluated on the same test split
