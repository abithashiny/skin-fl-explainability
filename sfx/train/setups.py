"""MODULES 6 and 7: local-only, central (pooled) and central site-conditioned training."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import ConcatDataset

from sfx.data.dataset import SiteDataset, make_loader, site_names
from sfx.models.resnet import build_model
from sfx.train.evaluation import artifact_reliance, artifact_transform, evaluate_all_sites
from sfx.train.registry import run_dir, save_model
from sfx.train.trainer import class_weights, fit, get_device
from sfx.utils.io import save_json
from sfx.utils.log import get_logger
from sfx.utils.runlog import RunTimer, guard_overwrite, write_run_meta
from sfx.utils.seed import set_seed

log = get_logger()


def _tcfg(cfg) -> dict:
    t = {"epochs": 10, "lr": 1e-4, "weight_decay": 1e-4, "batch_size": 32, "patience": 4, "num_workers": 0, "max_batches": None}
    t.update(cfg.get("train", {}))
    return t


def _finish(cfg, model, seed, device, out: Path, extra: dict) -> dict:
    res = {"test_by_site": evaluate_all_sites(model, cfg, seed, device)}
    rel = artifact_reliance(model, cfg, seed, device)
    if rel is not None:
        res["artifact_reliance"] = rel
    res.update(extra)
    return res


def run_local(cfg, site: str, seed: int = 0, device=None) -> dict:
    """Train on one site only; test on every site (shows how well a hospital-specific model transfers)."""
    set_seed(seed)
    device = device or get_device(cfg)
    t, tf = _tcfg(cfg), artifact_transform(cfg)
    d = run_dir(cfg, "local", seed, create=False)
    guard_overwrite(cfg, d / "models" / f"local_{site}.pt", f"local model for {site}")
    timer, stats = RunTimer(), {}
    train = SiteDataset(cfg, site, "train", seed, tf, augment=True)
    val = SiteDataset(cfg, site, "val", seed, tf)
    model = build_model(cfg, n_sites=0)
    log.info(f"[local {site}] {len(train)} train / {len(val)} val images on {device}")
    hist, _ = fit(model, make_loader(train, t["batch_size"], True, t["num_workers"]), make_loader(val, t["batch_size"]), device,
                  t["epochs"], t["lr"], t["weight_decay"], t["patience"], class_weights(train.labels, device), t["max_batches"], stats=stats)
    d = run_dir(cfg, "local", seed)
    save_model(d / "models" / f"local_{site}.pt", model)
    hist.to_csv(d / f"history_local_{site}.csv", index=False)
    budget = {"train_samples": stats.get("samples", 0), "optimizer_steps": stats.get("steps", 0), "epochs_run": len(hist),
              "best_epoch": int(hist.loc[hist["is_best"], "epoch"].iloc[-1]), "n_train_images": len(train), "communication_bytes": 0}
    res = _finish(cfg, model, seed, device, d, {"setup": "local", "site": site, "seed": seed, "budget": budget})
    write_run_meta(cfg, d / f"run_meta_local_{site}.json", f"local_{site}", seed, timer, device, budget)
    prev = d / "metrics.json"
    all_res = {}
    if prev.exists():
        import json
        all_res = json.load(open(prev))
    all_res[site] = res
    save_json(all_res, prev)
    return res


def run_central(cfg, seed: int = 0, site_conditioned: bool = False, device=None) -> dict:
    """Pool the training data of cfg.central.sites into one model (upper bound). site_conditioned=True adds a site embedding (Module 7)."""
    set_seed(seed)
    device = device or get_device(cfg)
    t, tf = _tcfg(cfg), artifact_transform(cfg)
    name = "site_conditioned" if site_conditioned else "central"
    guard_overwrite(cfg, run_dir(cfg, name, seed, create=False) / "metrics.json", f"{name} run")
    timer, stats = RunTimer(), {}
    avail = site_names(cfg)
    sites = [s for s in cfg.get("central", {}).get("sites", ["S1", "S2", "S3"]) if s in avail]
    if not sites:
        raise ValueError("None of central.sites exist in the site table.")
    train = ConcatDataset([SiteDataset(cfg, s, "train", seed, tf, augment=True) for s in sites])
    val = {s: make_loader(SiteDataset(cfg, s, "val", seed, tf), t["batch_size"]) for s in sites}    # per-site validation -> mean-AUC selection
    labels = pd.concat([pd.Series(d.labels) for d in train.datasets]).to_numpy()
    model = build_model(cfg, n_sites=len(avail) if site_conditioned else 0)
    log.info(f"[{name}] sites {sites}: {len(train)} train images, validation per site {{{', '.join(f'{k}: {len(v.dataset)}' for k, v in val.items())}}} on {device}")
    hist, _ = fit(model, make_loader(train, t["batch_size"], True, t["num_workers"]), val, device,
                  t["epochs"], t["lr"], t["weight_decay"], t["patience"], class_weights(labels, device), t["max_batches"], stats=stats)
    d = run_dir(cfg, name, seed)
    save_model(d / "models" / "global.pt", model)
    hist.to_csv(d / "history.csv", index=False)
    budget = {"train_samples": stats.get("samples", 0), "optimizer_steps": stats.get("steps", 0), "epochs_run": len(hist),
              "best_epoch": int(hist.loc[hist["is_best"], "epoch"].iloc[-1]), "n_train_images": len(train), "communication_bytes": 0}
    res = _finish(cfg, model, seed, device, d, {"setup": name, "sites": sites, "seed": seed, "budget": budget})
    write_run_meta(cfg, d / "run_meta.json", name, seed, timer, device, budget)
    save_json(res, d / "metrics.json")
    return res
