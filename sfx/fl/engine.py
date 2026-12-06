"""MODULES 8 and 9: in-process federated-learning simulation (FedAvg, FedPer, FedBN, Ditto).

Each site in cfg.fl.clients is a client. Every round:
  1. the client loads the current global values of the SHARED parameters (its personal parameters stay as they were)
  2. it trains locally for cfg.fl.local_epochs epochs on its own training data
  3. the server averages the shared parameters, weighted by the clients' number of training images
Ditto additionally trains a personal model per client with a proximal pull towards the global model.
Evaluation uses each client's PERSONALIZED model (for FedAvg that is simply the global model)."""
from __future__ import annotations

import copy
from typing import Dict

import numpy as np
import pandas as pd
import torch

from sfx.data.dataset import SiteDataset, make_loader, site_names
from sfx.data.paired import PairedArtifactDataset
from sfx.fl.core import METHODS, aggregate, shared_keys
from sfx.models.resnet import build_model
from sfx.train.evaluation import artifact_reliance, artifact_transform, evaluate_all_sites
from sfx.train.registry import run_dir, save_model
from sfx.train.trainer import class_weights, evaluate, get_device, train_one_epoch
from sfx.utils.io import save_json
from sfx.utils.log import get_logger
from sfx.utils.runlog import RunTimer, guard_overwrite, write_run_meta
from sfx.utils.seed import set_seed

log = get_logger()


def _cpu(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


def _flcfg(cfg) -> dict:
    f = {"clients": ["S1", "S2", "S3"], "rounds": 10, "local_epochs": 1, "lr": 1e-4, "weight_decay": 1e-4, "batch_size": 32,
         "eval_every": 1, "ditto_mu": 0.1, "ditto_local_epochs": 1, "select": "best_val", "max_batches": None, "num_workers": 0,
         "sc": None, "train_artifact": None, "train_seed": None}
    f.update(cfg.get("fl", {}))
    return f


def run_federated(cfg, method: str, seed: int = 0, device=None) -> dict:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    f = _flcfg(cfg)
    set_seed(int(f["train_seed"]) if f.get("train_seed") is not None else seed)   # train_seed decouples training randomness from the split seed (noise-floor experiments)
    device = device or get_device(cfg)
    guard_overwrite(cfg, run_dir(cfg, method, seed, create=False) / "metrics.json", f"{method} run")
    timer, stats = RunTimer(), {}
    f = _flcfg(cfg)
    avail = site_names(cfg)
    clients = [c for c in f["clients"] if c in avail]
    if len(clients) < 2:
        raise ValueError(f"Need at least 2 clients, found {clients}. Check fl.clients and the site table.")
    tf = artifact_transform(cfg)
    bs = int(f["batch_size"])
    sc = f.get("sc") or None     # selective explanation consistency: {clients: [S6], lambda_pred, lambda_cam, move_prob}
    sc_clients = [c for c in (sc or {}).get("clients", []) if c in clients] if sc else []
    # DECORRELATING AUGMENTATION (alternative method): for the listed clients the TRAINING ruler is inserted with the same probability in both
    # classes, so no association with the label remains; validation/test keep the planted association (cfg.artifact).
    ta = f.get("train_artifact") or None
    ta_clients = [c for c in (ta or {}).get("clients", []) if c in clients] if ta else []
    cfg_train = {**cfg, "artifact": {**cfg["artifact"], "p_malignant": float(ta["p_malignant"]), "p_benign": float(ta["p_benign"])}} if ta_clients else cfg
    tf_train = {c: (artifact_transform(cfg_train) if c in ta_clients else tf) for c in clients}
    train_ds = {c: (PairedArtifactDataset(cfg_train, c, "train", seed, True, float(sc.get("move_prob", 0.5))) if c in sc_clients else SiteDataset(cfg, c, "train", seed, tf_train[c], augment=True)) for c in clients}
    sc_stats = {c: {} for c in sc_clients}
    val_loader = {c: make_loader(SiteDataset(cfg, c, "val", seed, tf), bs) for c in clients}
    train_loader = {c: make_loader(train_ds[c], bs, True, int(f["num_workers"])) for c in clients}
    n_train = {c: len(train_ds[c]) for c in clients}
    cw = {c: class_weights(train_ds[c].labels, device) for c in clients}

    work = build_model(cfg, n_sites=0).to(device)
    keys = shared_keys(work, method)
    param_names = [n for n, _ in work.named_parameters()]
    global_state = _cpu(work.state_dict())
    client_state = {c: copy.deepcopy(global_state) for c in clients}
    personal = {c: copy.deepcopy(global_state) for c in clients} if method == "ditto" else None
    log.info(f"[{method}] clients {clients}, train sizes {n_train}, shared tensors {len(keys)}/{len(global_state)}, device {device}")

    def personalized(c: str) -> Dict[str, torch.Tensor]:
        if method == "ditto":
            return personal[c]
        s = dict(client_state[c])
        for k in keys:
            s[k] = global_state[k]
        return s

    history, best = [], {"score": -1.0, "round": 0, "states": None, "global": None}
    for r in range(1, int(f["rounds"]) + 1):
        ref = {n: global_state[n] for n in param_names}   # global weights at the start of the round (Ditto's anchor)
        updates, weights, losses, sc_round = [], [], {}, {}
        for c in clients:
            work.load_state_dict({**client_state[c], **{k: global_state[k] for k in keys}})
            opt = torch.optim.AdamW(work.parameters(), lr=float(f["lr"]), weight_decay=float(f["weight_decay"]))
            s0 = dict(stats)
            for _ in range(int(f["local_epochs"])):
                losses[c] = train_one_epoch(work, train_loader[c], opt, device, cw[c], max_batches=f["max_batches"], stats=stats,
                                            consistency=sc if c in sc_clients else None)
            if c in sc_clients:          # mean consistency terms over the artifact pairs seen by this client this round
                npair = stats.get("sc_pairs", 0) - s0.get("sc_pairs", 0)
                sc_round[f"sc_pairs_{c}"] = npair
                sc_round[f"sc_pred_{c}"] = (stats.get("sc_pred_sum", 0.0) - s0.get("sc_pred_sum", 0.0)) / max(npair, 1)
                sc_round[f"sc_cam_{c}"] = (stats.get("sc_cam_sum", 0.0) - s0.get("sc_cam_sum", 0.0)) / max(npair, 1)
            client_state[c] = _cpu(work.state_dict())
            updates.append({k: client_state[c][k] for k in keys})
            weights.append(n_train[c])
            if method == "ditto":
                work.load_state_dict(personal[c])
                opt_p = torch.optim.AdamW(work.parameters(), lr=float(f["lr"]), weight_decay=float(f["weight_decay"]))
                for _ in range(int(f["ditto_local_epochs"])):
                    train_one_epoch(work, train_loader[c], opt_p, device, cw[c], prox_ref=ref, prox_mu=float(f["ditto_mu"]), max_batches=f["max_batches"], stats=stats)
                personal[c] = _cpu(work.state_dict())
        global_state.update(aggregate(updates, weights, keys))

        row = {"round": r, **{f"train_loss_{c}": losses[c] for c in clients}, **sc_round}
        if r % int(f["eval_every"]) == 0 or r == int(f["rounds"]):
            aucs = {}
            for c in clients:
                work.load_state_dict(personalized(c))
                m = evaluate(work, val_loader[c], device)
                aucs[c] = m["auc"] if not np.isnan(m["auc"]) else m["balanced_accuracy"]
                row[f"val_auc_{c}"] = m["auc"]
            row["mean_val_auc"] = float(np.mean(list(aucs.values())))
            if row["mean_val_auc"] > best["score"] or f["select"] == "last":
                best = {"score": row["mean_val_auc"], "round": r, "states": {c: copy.deepcopy(personalized(c)) for c in clients}, "global": copy.deepcopy(global_state)}
            log.info(f"[{method}] round {r:02d}  mean val AUC {row['mean_val_auc']:.4f}  " + "  ".join(f"{c}:{aucs[c]:.3f}" for c in clients))
        history.append(row)

    d = run_dir(cfg, method, seed)
    shared_bytes = int(sum(global_state[k].numel() * global_state[k].element_size() for k in keys))
    budget = {"train_samples": stats.get("samples", 0), "optimizer_steps": stats.get("steps", 0), "rounds": int(f["rounds"]),
              "local_epochs_per_round": int(f["local_epochs"]), "n_clients": len(clients), "best_round": best["round"],
              "aggregation_weights": {c: n_train[c] / sum(n_train.values()) for c in clients}, "shared_param_bytes": shared_bytes,
              "communication_bytes": 2 * shared_bytes * len(clients) * int(f["rounds"]),   # upload + download, all rounds
              "ditto_extra_local_epochs": int(f["ditto_local_epochs"]) if method == "ditto" else 0,
              "train_seed": f.get("train_seed"), "decorrelating_augmentation": ({"clients": ta_clients, "p_malignant": float(ta["p_malignant"]), "p_benign": float(ta["p_benign"])} if ta_clients else None),
              "selective_consistency": ({"clients": sc_clients, "lambda_pred": float(sc["lambda_pred"]), "lambda_cam": float(sc["lambda_cam"]), "cam_mode": sc.get("cam_mode", "tv"), "bn_safe": bool(sc.get("bn_safe", False)), "move_prob": float(sc.get("move_prob", 0.5)),
                                         "artifact_pairs_seen": int(stats.get("sc_pairs", 0))} if sc_clients else None)}
    work.load_state_dict(best["global"])
    save_model(d / "models" / "global.pt", work.cpu())
    results = {"setup": method, "seed": seed, "clients": clients, "best_round": best["round"], "n_train": n_train, "budget": budget, "by_client": {}}
    for c in clients:
        work.load_state_dict(best["states"][c])
        if method != "fedavg":
            save_model(d / "models" / f"client_{c}.pt", work)
        work.to(device)
        res = {"test_by_site": evaluate_all_sites(work, cfg, seed, device)}
        rel = artifact_reliance(work, cfg, seed, device)
        if rel is not None:
            res["artifact_reliance"] = rel
        results["by_client"][c] = res
        work.cpu()
    pd.DataFrame(history).to_csv(d / "history.csv", index=False)
    write_run_meta(cfg, d / "run_meta.json", method, seed, timer, device, budget,
                   {"shared_keys_count": len(keys), "total_keys": len(global_state), "shared_keys_preview": keys[:5], "ditto_mu": float(f["ditto_mu"]) if method == "ditto" else None})
    save_json(results, d / "metrics.json")
    log.info(f"[{method}] done (best round {best['round']}) -> {d}")
    return results
