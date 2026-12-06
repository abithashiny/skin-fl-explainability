"""Stage 3a: correlation bug, richer metrics, matched checkpoint selection, run logging, overwrite protection."""
import json

import numpy as np
import pytest

from sfx.data.artifacts import PlantedArtifact, measure_correlation
from sfx.data.dataset import SiteDataset, make_loader
from sfx.fl.engine import run_federated
from sfx.metrics.prediction import bootstrap_ci, compute_metrics, mean_site_score
from sfx.models.resnet import build_model
from sfx.train.registry import run_dir
from sfx.train.setups import run_central
from sfx.train.trainer import class_weights, fit
from sfx.utils.config import runs_dir
from sfx.utils.runlog import RunExists


def test_measure_correlation_accepts_one_shot_iterator():
    a = PlantedArtifact("ruler", ["S6"], 0.8, 0.2, seed=1)
    rows = [(f"u{i}", i % 2) for i in range(2000)]
    c = measure_correlation(zip(*zip(*rows)), a)           # a zip object, as run_module5 passes it
    assert c["n_benign"] == 1000 and c["n_malignant"] == 1000
    assert abs(c["p_artifact_given_benign"] - 0.2) < 0.05 and abs(c["p_artifact_given_malignant"] - 0.8) < 0.05


def test_metrics_confusion_precision_threshold():
    m = compute_metrics([0, 0, 1, 1, 1], [0.2, 0.7, 0.6, 0.9, 0.4])
    assert (m["tp"], m["tn"], m["fp"], m["fn"]) == (2, 1, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3) and m["sensitivity"] == pytest.approx(2 / 3) and m["threshold"] == 0.5
    assert compute_metrics([0, 1], [0.4, 0.6], threshold=0.7)["tp"] == 0
    assert np.isnan(compute_metrics([0, 0], [0.1, 0.2])["precision"])      # no positive predictions -> undefined, not 0


def test_bootstrap_ci_brackets_point_estimate_and_is_reproducible():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.clip(y * 0.3 + rng.random(400) * 0.7, 0, 1)
    ci = bootstrap_ci(y, p, "auc", n_boot=200)
    point = compute_metrics(y, p)["auc"]
    assert ci["lo"] < point < ci["hi"] and ci == bootstrap_ci(y, p, "auc", n_boot=200)


def test_mean_site_score_falls_back_to_balanced_accuracy():
    s = mean_site_score({"a": {"auc": 0.9, "balanced_accuracy": 0.5}, "b": {"auc": float("nan"), "balanced_accuracy": 0.7}})
    assert s == pytest.approx(0.8)


def test_fit_selects_checkpoint_by_mean_site_val_auc(data_ready):
    cfg = data_ready
    tr = SiteDataset(cfg, "S1", "train", 0, augment=True)
    val = {s: make_loader(SiteDataset(cfg, s, "val", 0), 8) for s in ("S1", "S2")}
    stats = {}
    hist, _ = fit(build_model(cfg), make_loader(tr, 8, True), val, "cpu", 3, 1e-3, patience=5,
                  weights=class_weights(tr.labels, "cpu"), max_batches=2, verbose=False, stats=stats)
    assert {"val_auc_S1", "val_auc_S2", "val_score_mean_auc"} <= set(hist.columns)
    mean_of_sites = hist[["val_auc_S1", "val_auc_S2"]].mean(axis=1)
    np.testing.assert_allclose(hist["val_score_mean_auc"], mean_of_sites, atol=1e-9)
    assert hist["is_best"].sum() >= 1 and stats["steps"] <= 3 * 2 and stats["samples"] > 0


def test_central_writes_meta_budget_and_refuses_overwrite(data_ready):
    run_central(data_ready, 0)
    d = run_dir(data_ready, "central", 0, create=False)
    meta = json.load(open(d / "run_meta.json"))
    assert meta["budget"]["train_samples"] > 0 and "mean over sites" in meta["selection_criterion"] and meta["config"]["train"]["epochs"] == 2
    assert meta["environment"]["torch"] and meta["train_seconds"] >= 0
    with pytest.raises(RunExists):
        run_central(data_ready, 0)
    cfg2 = json.loads(json.dumps(data_ready))
    cfg2["project"]["allow_overwrite"] = True
    run_central(cfg2, 0)                                   # explicit opt-in works


def test_federated_budget_and_runs_dir_override(data_ready, tmp_path):
    cfg = json.loads(json.dumps(data_ready))
    cfg["project"]["runs_dir"] = str(tmp_path / "elsewhere")
    res = run_federated(cfg, "fedavg", 0)
    assert runs_dir(cfg) == tmp_path / "elsewhere" and (tmp_path / "elsewhere" / "fedavg_seed0" / "run_meta.json").exists()
    b = res["budget"]
    assert b["rounds"] == 2 and b["n_clients"] == 3 and abs(sum(b["aggregation_weights"].values()) - 1) < 1e-9
    assert b["communication_bytes"] == 2 * b["shared_param_bytes"] * 3 * 2 and b["train_samples"] > 0
    assert not (runs_dir(data_ready) / "fedavg_seed0").exists()          # default location untouched
    with pytest.raises(RunExists):
        run_federated(cfg, "fedavg", 0)
