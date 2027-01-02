"""Q1 Revision - Stage 1: Resume-safe matched-control FL experiment runner.

Guarantees for each (method, split_seed, train_seed):
  - baseline, matched (ruler-free S6), aug (p1=p0=0.5), and reversed (p1=0.2, p0=0.8)
    share the EXACT same split seed, training seed, initial model weights, S6 images,
    aggregation weights, and CLEAN validation set.
  - The ONLY difference between `baseline` and `matched` is whether the ruler is drawn.
  - Every run writes atomically and drops a `done.json` marker when complete.
  - If the laptop shuts down or is interrupted, re-running the exact same command skips
    every completed run and resumes from the next incomplete run.

Existing results_v1/..results_v5/, configs/, and demo/ are NEVER modified.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sfx.data.artifacts import PlantedArtifact
from sfx.data.preprocess import load_cache
from sfx.fl.core import aggregate, shared_keys
from sfx.metrics.prediction import compute_metrics
from sfx.models.resnet import build_model
from sfx.train.trainer import class_weights, evaluate, get_device, train_one_epoch
from sfx.utils.log import get_logger
from sfx.utils.seed import set_seed

log = get_logger()

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def _cpu(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


class Stage1SiteDataset(Dataset):
    """Lightweight read-only dataset backed by preloaded cache arrays and module4 tables."""

    def __init__(
        self,
        df: pd.DataFrame,
        images: np.ndarray,
        index_df: pd.DataFrame,
        site: str,
        site_idx: int,
        artifact: Optional[PlantedArtifact] = None,
        augment: bool = False,
        seed_offset: int = 0,
    ):
        self.df = df.reset_index(drop=True)
        self.images = images
        self.index_df = index_df
        self.site = site
        self.site_idx = site_idx
        self.artifact = artifact
        self.augment = augment
        self.seed_offset = seed_offset
        self.labels = self.df["label"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        r = self.df.iloc[i]
        k = int(r["cache_row"])
        arr = np.array(self.images[k])
        art_present = False
        if self.artifact is not None:
            tm = {"uid": r["orig_uid"], "label": int(r["label"]), "site": self.site}
            arr, art_mask = self.artifact.render(arr, tm)
            art_present = bool(art_mask.any())
        if self.augment:
            if np.random.random() < 0.5:
                arr = arr[:, ::-1]
            if np.random.random() < 0.5:
                arr = arr[::-1]
        arr = np.ascontiguousarray(arr)
        x = torch.from_numpy(arr).permute(2, 0, 1).float().div(255.0)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return {
            "image": x,
            "label": int(r["label"]),
            "site_idx": self.site_idx,
            "uid": str(r["uid"]),
            "orig_uid": str(r["orig_uid"]),
            "group_id": str(r["group_id"]),
            "site": self.site,
            "art_present": int(art_present),
        }


def make_arm_artifact(cfg: dict, arm: str, mode: str) -> PlantedArtifact:
    a = cfg["artifact"]
    site = a.get("site", "S6")
    kind = a.get("kind", "ruler")
    aseed = int(a.get("seed", 0))
    if arm == "baseline":
        p1, p0 = float(a["p_malignant"]), float(a["p_benign"])
    elif arm == "matched":
        p1, p0 = 0.0, 0.0
    elif arm == "aug":
        p1, p0 = 0.5, 0.5
    elif arm == "reversed":
        p1, p0 = float(a["p_benign"]), float(a["p_malignant"])  # 0.2 / 0.8
    elif arm == "no_s6":
        p1, p0 = float(a["p_malignant"]), float(a["p_benign"])
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return PlantedArtifact(kind, [site], p1, p0, aseed, mode)


def make_eval_artifact(cfg: dict, mode: str) -> PlantedArtifact:
    """Standard evaluation artifact on S6 using baseline decision rule (0.8/0.2) across all arms."""
    a = cfg["artifact"]
    return PlantedArtifact(
        a.get("kind", "ruler"),
        [a.get("site", "S6")],
        float(a["p_malignant"]),
        float(a["p_benign"]),
        int(a.get("seed", 0)),
        mode,
    )


@torch.no_grad()
def predict_dataset(model: torch.nn.Module, ds: Stage1SiteDataset, device, batch_size: int = 64) -> pd.DataFrame:
    model.eval()
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    rows = []
    for batch in dl:
        x = batch["image"].to(device)
        p = torch.softmax(model(x), dim=1)[:, 1].detach().cpu().numpy()
        for idx in range(len(p)):
            rows.append(
                {
                    "image_id": batch["uid"][idx],
                    "orig_uid": batch["orig_uid"][idx],
                    "group_id": batch["group_id"][idx],
                    "site": batch["site"][idx],
                    "label": int(batch["label"][idx]),
                    "art_present": int(batch["art_present"][idx]),
                    "p_mal": float(p[idx]),
                }
            )
    return pd.DataFrame(rows)


def compute_dp_on_s6(
    model: torch.nn.Module,
    s6_df: pd.DataFrame,
    images: np.ndarray,
    index_df: pd.DataFrame,
    site_idx: int,
    cfg: dict,
    device,
    batch_size: int = 64,
) -> dict:
    """Computes paired ruler shift dP = mean(P(mal|planted) - P(mal|none)) on S6."""
    art_planted = make_eval_artifact(cfg, "planted")
    art_none = make_eval_artifact(cfg, "none")
    ds_p = Stage1SiteDataset(s6_df, images, index_df, "S6", site_idx, artifact=art_planted, augment=False)
    ds_n = Stage1SiteDataset(s6_df, images, index_df, "S6", site_idx, artifact=art_none, augment=False)
    df_p = predict_dataset(model, ds_p, device, batch_size)
    df_n = predict_dataset(model, ds_n, device, batch_size)
    # Only images where the ruler is actually drawn in planted mode contribute to ruler-present shift
    mask = df_p["art_present"].to_numpy() == 1
    diff = df_p["p_mal"].to_numpy() - df_n["p_mal"].to_numpy()
    dp_all = float(np.mean(diff))
    dp_ruled = float(np.mean(diff[mask])) if mask.any() else float("nan")
    return {"dP_all": dp_all, "dP_ruled": dp_ruled, "n_ruled": int(mask.sum()), "n_total": int(len(df_p))}


def run_one(
    cfg: dict,
    method: str,
    arm: str,
    split_seed: int,
    train_seed: int,
    members: pd.DataFrame,
    splits: pd.DataFrame,
    images: np.ndarray,
    index_df: pd.DataFrame,
    device,
    out_root: Path,
) -> Path:
    run_dir = out_root / "runs" / method / arm / f"split{split_seed}_train{train_seed}"
    done_file = run_dir / "done.json"
    if done_file.exists():
        log.info(f"[SKIP done] {method} | {arm} | split={split_seed} train={train_seed}")
        return run_dir

    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    f = cfg["fl"]
    base_clients = list(f["base_clients"])
    art_client = str(f["artifact_client"])
    clients = base_clients if arm == "no_s6" else base_clients + [art_client]
    all_sites = sorted(members["site"].unique())
    site_to_idx = {s: i for i, s in enumerate(all_sites)}

    sp = splits[splits["seed"] == split_seed][["uid", "split"]]
    merged = members.merge(sp, on="uid")

    def site_split_df(s: str, split_name: str) -> pd.DataFrame:
        return merged[(merged["site"] == s) & (merged["split"] == split_name)].reset_index(drop=True)

    # Set exact training seed BEFORE model init so baseline, matched, aug, reversed start identically!
    set_seed(train_seed)
    work = build_model(cfg, n_sites=0).to(device)
    keys = shared_keys(work, method)
    param_names = [n for n, _ in work.named_parameters()]
    global_state = _cpu(work.state_dict())
    client_state = {c: copy.deepcopy(global_state) for c in clients}
    personal = {c: copy.deepcopy(global_state) for c in clients} if method == "ditto" else None

    bs = int(f["batch_size"])
    train_art = make_arm_artifact(cfg, arm, "planted")
    train_ds = {}
    val_ds_clean = {}
    for c in clients:
        tr_df = site_split_df(c, "train")
        va_df = site_split_df(c, "val")
        # Only S6 receives train_art (matched has p1=p0=0.0, so ruler is NEVER drawn)
        art_c = train_art if c == art_client else None
        train_ds[c] = Stage1SiteDataset(tr_df, images, index_df, c, site_to_idx[c], artifact=art_c, augment=True)
        # Clean validation set for ALL clients (no ruler during checkpoint selection!)
        val_ds_clean[c] = Stage1SiteDataset(va_df, images, index_df, c, site_to_idx[c], artifact=None, augment=False)

    n_train = {c: len(train_ds[c]) for c in clients}
    cw = {c: class_weights(train_ds[c].labels, device) for c in clients}
    val_loader = {c: DataLoader(val_ds_clean[c], batch_size=64, shuffle=False, num_workers=0) for c in clients}

    s6_test_df = site_split_df(art_client, "test")

    def personalized(c: str) -> Dict[str, torch.Tensor]:
        if method == "ditto":
            return personal[c]
        s = dict(client_state[c])
        for k in keys:
            s[k] = global_state[k]
        return s

    rounds = int(f["rounds"])
    history = []
    best = {"score": -1.0, "round": 0, "states": None, "global": None}

    log.info(
        f"[START] {method} | {arm} | split={split_seed} train={train_seed} | clients={clients} | device={device}"
    )
    for r in range(1, rounds + 1):
        # Deterministic per-round seeding so batch order is identical across baseline/matched/aug/reversed
        set_seed(train_seed * 1000 + r)
        ref = {n: global_state[n] for n in param_names}
        updates, weights, losses = [], [], {}
        for c in clients:
            # Make RNG state per client deterministic and independent of whether ruler is drawn
            set_seed(train_seed * 10000 + r * 100 + site_to_idx[c])
            np.random.seed(train_seed * 10000 + r * 100 + site_to_idx[c])
            train_loader_c = DataLoader(train_ds[c], batch_size=bs, shuffle=True, num_workers=int(f["num_workers"]))
            work.load_state_dict({**client_state[c], **{k: global_state[k] for k in keys}})
            opt = torch.optim.AdamW(work.parameters(), lr=float(f["lr"]), weight_decay=float(f["weight_decay"]))
            for _ in range(int(f["local_epochs"])):
                losses[c] = train_one_epoch(work, train_loader_c, opt, device, cw[c])
            client_state[c] = _cpu(work.state_dict())
            updates.append({k: client_state[c][k] for k in keys})
            weights.append(n_train[c])
            if method == "ditto":
                set_seed(train_seed * 10000 + r * 100 + site_to_idx[c] + 50)
                np.random.seed(train_seed * 10000 + r * 100 + site_to_idx[c] + 50)
                p_loader_c = DataLoader(train_ds[c], batch_size=bs, shuffle=True, num_workers=int(f["num_workers"]))
                work.load_state_dict(personal[c])
                opt_p = torch.optim.AdamW(work.parameters(), lr=float(f["lr"]), weight_decay=float(f["weight_decay"]))
                for _ in range(int(f["ditto_local_epochs"])):
                    train_one_epoch(work, p_loader_c, opt_p, device, cw[c], prox_ref=ref, prox_mu=float(f["ditto_mu"]))
                personal[c] = _cpu(work.state_dict())
        global_state.update(aggregate(updates, weights, keys))

        row = {"round": r, **{f"train_loss_{c}": float(losses[c]) for c in clients}}
        aucs = {}
        for c in clients:
            work.load_state_dict(personalized(c))
            m = evaluate(work, val_loader[c], device)
            aucs[c] = float(m["auc"]) if not np.isnan(m["auc"]) else float(m["balanced_accuracy"])
            row[f"val_auc_{c}"] = float(m["auc"])
        row["mean_val_auc_clean"] = float(np.mean(list(aucs.values())))
        # Evaluate per-round dP on S6 using global (or S1 for clean-client transfer tracking)
        eval_client = "S1" if "S1" in clients else clients[0]
        work.load_state_dict(personalized(eval_client))
        dp_r = compute_dp_on_s6(work, s6_test_df, images, index_df, site_to_idx["S6"], cfg, device)
        row["dP_ruled_evalS1"] = dp_r["dP_ruled"]
        row["dP_all_evalS1"] = dp_r["dP_all"]

        if row["mean_val_auc_clean"] > best["score"]:
            best = {
                "score": row["mean_val_auc_clean"],
                "round": r,
                "states": {c: copy.deepcopy(personalized(c)) for c in clients},
                "global": copy.deepcopy(global_state),
            }
        history.append(row)
        log.info(
            f"  r{r:02d}/{rounds:02d} clean_val_AUC={row['mean_val_auc_clean']:.4f} "
            f"dP_ruled(S1)={row['dP_ruled_evalS1']:+.4f}"
        )

    # Save history
    pd.DataFrame(history).to_csv(run_dir / "per_round.csv", index=False)

    # Save final & best predictions into one table for this run
    pred_dfs = []
    conds = list(cfg["stage1"].get("eval_conditions", ["planted", "none", "flipped"]))
    ckpt_sets = [("best", best["round"], best["states"])]
    if best["round"] != rounds:
        ckpt_sets.append(("last", rounds, {c: personalized(c) for c in clients}))

    eval_sites = base_clients + [art_client]
    metrics_out = {
        "method": method,
        "arm": arm,
        "split_seed": split_seed,
        "train_seed": train_seed,
        "clients": clients,
        "n_train": n_train,
        "aggregation_weights": {c: n_train[c] / sum(n_train.values()) for c in clients},
        "best_round": best["round"],
        "best_clean_val_auc": best["score"],
        "wall_seconds": round(time.time() - t0, 2),
        "by_eval_client": {},
    }

    for tag, rnd, state_map in ckpt_sets:
        for ec in base_clients:
            if ec not in state_map:
                continue
            work.load_state_dict(state_map[ec])
            work.to(device)
            # Clean test predictions on S1, S2, S3
            for s in base_clients:
                s_df = site_split_df(s, "test")
                ds_clean = Stage1SiteDataset(s_df, images, index_df, s, site_to_idx[s], artifact=None, augment=False)
                pdf = predict_dataset(work, ds_clean, device)
                pdf["method"] = method
                pdf["arm"] = arm
                pdf["split_seed"] = split_seed
                pdf["train_seed"] = train_seed
                pdf["round"] = rnd
                pdf["ckpt_tag"] = tag
                pdf["eval_client"] = ec
                pdf["condition"] = "clean"
                pred_dfs.append(pdf)
                if tag == "best":
                    bm = compute_metrics(pdf["label"].to_numpy(), pdf["p_mal"].to_numpy())
                    metrics_out["by_eval_client"].setdefault(ec, {})[s] = bm

            # S6 test predictions under planted, none, flipped (using baseline 0.8/0.2 rule)
            for cond in conds:
                art_eval = make_eval_artifact(cfg, cond)
                ds_s6 = Stage1SiteDataset(s6_test_df, images, index_df, "S6", site_to_idx["S6"], artifact=art_eval, augment=False)
                pdf = predict_dataset(work, ds_s6, device)
                pdf["method"] = method
                pdf["arm"] = arm
                pdf["split_seed"] = split_seed
                pdf["train_seed"] = train_seed
                pdf["round"] = rnd
                pdf["ckpt_tag"] = tag
                pdf["eval_client"] = ec
                pdf["condition"] = cond
                pred_dfs.append(pdf)

    all_preds = pd.concat(pred_dfs, ignore_index=True)
    # Atomic write: write tmp then rename
    tmp_pred = run_dir / "predictions.csv.tmp"
    all_preds.to_csv(tmp_pred, index=False)
    tmp_pred.replace(run_dir / "predictions.csv")

    tmp_met = run_dir / "metrics.json.tmp"
    tmp_met.write_text(json.dumps(metrics_out, indent=2))
    tmp_met.replace(run_dir / "metrics.json")

    # Save best global model checkpoint for Stage 5 mechanistic analyses
    ckpt_dir = run_dir / "models"
    ckpt_dir.mkdir(exist_ok=True)
    torch.save({"state_dict": best["global"], "n_sites": 0, "site_dim": int(cfg["model"].get("site_dim", 8))}, ckpt_dir / "global_best.pt")

    # Mark run complete LAST so interrupted runs are automatically re-run on resume
    done_tmp = run_dir / "done.json.tmp"
    done_tmp.write_text(json.dumps({"completed": True, "wall_seconds": metrics_out["wall_seconds"], "best_round": best["round"]}))
    done_tmp.replace(done_file)

    log.info(f"[DONE] {method} | {arm} | split={split_seed} train={train_seed} ({metrics_out['wall_seconds']:.1f}s)")
    return run_dir


def rebuild_master_predictions(out_root: Path) -> int:
    pred_files = sorted((out_root / "runs").glob("*/*/*/predictions.csv"))
    if not pred_files:
        return 0
    dfs = []
    for pf in pred_files:
        if (pf.parent / "done.json").exists():
            dfs.append(pd.read_csv(pf))
    if not dfs:
        return 0
    master = pd.concat(dfs, ignore_index=True)
    tmp = out_root / "all_predictions.csv.tmp"
    master.to_csv(tmp, index=False)
    tmp.replace(out_root / "all_predictions.csv")
    return len(dfs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/q1_stage1_matched.yaml")
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--split-seeds", nargs="*", type=int, default=None)
    ap.add_argument("--train-seeds", nargs="*", type=int, default=None)
    ap.add_argument("--max-runs", type=int, default=None, help="Stop cleanly after N new runs (resume-safe)")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    out_root = Path(cfg["project"]["results_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    src_root = Path(cfg["project"]["source_results_dir"])
    cache_path = Path(cfg["project"]["cache_dir"])

    s1 = cfg["stage1"]
    methods = args.methods or list(s1["methods"])
    arms = args.arms or list(s1["arms"])
    split_seeds = args.split_seeds if args.split_seeds is not None else list(s1["split_seeds"])
    train_seeds = args.train_seeds if args.train_seeds is not None else list(s1["train_seeds"])

    jobs = []
    for m in methods:
        for ss in split_seeds:
            for ts in train_seeds:
                for arm in arms:
                    run_dir = out_root / "runs" / m / arm / f"split{ss}_train{ts}"
                    is_done = (run_dir / "done.json").exists()
                    jobs.append((m, arm, ss, ts, is_done))

    n_done = sum(1 for j in jobs if j[4])
    n_todo = len(jobs) - n_done
    log.info(f"Stage 1 queue: {len(jobs)} total | {n_done} already completed | {n_todo} remaining")
    if args.dry_run:
        for m, arm, ss, ts, is_done in jobs:
            print(f"  [{'DONE' if is_done else 'TODO'}] {m:7s} {arm:9s} split={ss} train={ts}")
        return

    if n_todo == 0:
        n_merged = rebuild_master_predictions(out_root)
        log.info(f"All requested runs are complete. Master table refreshed ({n_merged} runs).")
        return

    device = torch.device(args.device) if args.device else get_device({"train": {"device": "auto"}})
    members = pd.read_csv(src_root / "module4" / "site_membership.csv")
    splits = pd.read_csv(src_root / "module4" / "splits.csv")
    images, _, index_df = load_cache(cache_path)
    index_df = index_df.set_index("cache_row")

    executed = 0
    for m, arm, ss, ts, is_done in jobs:
        if is_done:
            continue
        if args.max_runs is not None and executed >= args.max_runs:
            log.info(f"Reached --max-runs={args.max_runs}. Progress saved safely; re-run to resume.")
            break
        run_one(cfg, m, arm, ss, ts, members, splits, images, index_df, device, out_root)
        executed += 1
        # Keep master predictions table updated after every run
        rebuild_master_predictions(out_root)

    n_merged = rebuild_master_predictions(out_root)
    log.info(f"Session finished: executed {executed} new runs. Master table now has {n_merged} completed runs.")


if __name__ == "__main__":
    main()
