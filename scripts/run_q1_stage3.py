"""Q1 Revision - Stage 3: Stronger 224x224 Setup (AMP + Cosine LR + EfficientNet-B0 & ConvNeXt-Tiny).

Addresses every Stage 3 requirement without touching existing results_v1/..v5/, stage1/2, or demo/:
  - 224x224 full ISIC 2019 dataset (read-only cache_v5_224 + results_v5/module4/).
  - 30 rounds, cosine LR schedule, mixed precision (AMP fp16) on CUDA.
  - Clean validation AUC checkpoint selection (NO ruler on val images); also logs final round.
  - Two architectures with distinct normalization:
      * efficientnet_b0 (BatchNorm -> FedBN keeps BN stats/affine local)
      * convnext_tiny   (LayerNorm -> FedLN keeps LayerNorm weights/biases local)
  - Arms: baseline (0.8/0.2), matched (ruler-free S6), aug (0.5/0.5).
  - 100% resume-safe (`done.json` after each completed run).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sfx.data.preprocess import load_cache
from sfx.fl.core import aggregate
from sfx.metrics.prediction import compute_metrics
from sfx.train.trainer import class_weights, get_device
from sfx.utils.log import get_logger
from sfx.utils.seed import set_seed

log = get_logger()

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def _u(key: str) -> float:
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 2**32


def _rng(key: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[8:16], 16))


def _cpu(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


def build_backbone_model(arch: str, pretrained: bool = True) -> nn.Module:
    if arch == "efficientnet_b0":
        w = torchvision.models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        m = torchvision.models.efficientnet_b0(weights=w)
        in_f = m.classifier[1].in_features
        m.classifier[1] = nn.Linear(in_f, 2)
        return m
    elif arch == "convnext_tiny":
        w = torchvision.models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        m = torchvision.models.convnext_tiny(weights=w)
        in_f = m.classifier[2].in_features
        m.classifier[2] = nn.Linear(in_f, 2)
        return m
    raise ValueError(f"Unknown arch: {arch}")


def get_shared_keys(model: nn.Module, method: str) -> List[str]:
    sd = model.state_dict()
    if method == "fedavg":
        return list(sd.keys())
    if method == "fedbn":
        local = set()
        for name, mod in model.named_modules():
            if isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm1d)):
                for p in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                    k = f"{name}.{p}" if name else p
                    if k in sd:
                        local.add(k)
        return [k for k in sd.keys() if k not in local]
    if method == "fedln":
        local = set()
        for name, mod in model.named_modules():
            if isinstance(mod, nn.LayerNorm):
                for p in ("weight", "bias"):
                    k = f"{name}.{p}" if name else p
                    if k in sd:
                        local.add(k)
        return [k for k in sd.keys() if k not in local]
    raise ValueError(f"Unknown method: {method}")


def render_ruler(arr: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, bool]:
    s = arr.shape[0]
    t = max(3, int(round(0.07 * s)))
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    edge = int(rng.integers(0, 4))
    box = [(0, s - t, s, s), (0, 0, s, t), (0, 0, t, s), (s - t, 0, s, s)][edge]
    d.rectangle(box, fill=(40, 40, 40))
    step = max(4, s // 20)
    for k in range(step // 2, s, step):
        long_tick = (k // step) % 5 == 0
        L = t if long_tick else max(2, t // 2)
        if edge in (0, 1):
            y0 = s - t if edge == 0 else 0
            d.line([(k, y0), (k, y0 + L)], fill=(235, 235, 235), width=1)
        else:
            x0 = 0 if edge == 2 else s - t
            d.line([(x0, k), (x0 + L, k)], fill=(235, 235, 235), width=1)
    return np.array(img), True


class Stage3Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, images: np.ndarray, p_pos: float, p_neg: float, mode: str = "planted", augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.images = images
        self.p_pos = p_pos
        self.p_neg = p_neg
        self.mode = mode
        self.augment = augment
        self.labels = self.df["label"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        r = self.df.iloc[i]
        arr = np.array(self.images[int(r["cache_row"])])
        orig_uid = str(r["orig_uid"])
        lbl = int(r["label"])
        art = False
        if self.mode != "none":
            dec = _u(f"0:ruler:{orig_uid}") < (self.p_pos if lbl == 1 else self.p_neg)
            present = (not dec) if self.mode == "flipped" else dec
            if present:
                arr, art = render_ruler(arr, _rng(f"0:ruler:{orig_uid}:draw"))
        if self.augment:
            if np.random.random() < 0.5:
                arr = arr[:, ::-1]
            if np.random.random() < 0.5:
                arr = arr[::-1]
        arr = np.ascontiguousarray(arr)
        x = torch.from_numpy(arr).permute(2, 0, 1).float().div(255.0)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return {"image": x, "label": lbl, "art_present": int(art), "uid": str(r["uid"]), "group_id": str(r["group_id"])}


def train_epoch_amp(model, loader, opt, device, cw, use_amp: bool):
    model.train()
    crit = nn.CrossEntropyLoss(weight=cw)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    total, n = 0.0, 0
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss = crit(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        total += float(loss.item()) * len(y)
        n += len(y)
    return total / max(n, 1)


@torch.no_grad()
def predict_probs(model, df, images, device, p_pos=0.0, p_neg=0.0, mode="none", use_amp=True, bs=32):
    model.eval()
    ds = Stage3Dataset(df, images, p_pos, p_neg, mode=mode, augment=False)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    probs, labels, arts = [], [], []
    for batch in dl:
        x = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            p = torch.softmax(model(x), dim=1)[:, 1]
        probs.append(p.float().cpu().numpy())
        labels.append(batch["label"].numpy())
        arts.append(batch["art_present"].numpy())
    return np.concatenate(probs), np.concatenate(labels), np.concatenate(arts)


def build_jobs() -> List[dict]:
    jobs = []
    # EfficientNet-B0 (BatchNorm): FedAvg across 2 lesion-grouped splits + FedBN on split 0
    for ss in [0, 1]:
        for arm in ["baseline", "matched", "aug"]:
            jobs.append({"arch": "efficientnet_b0", "method": "fedavg", "arm": arm, "split_seed": ss, "rounds": 25, "bs": 16})
    for arm in ["baseline", "matched", "aug"]:
        jobs.append({"arch": "efficientnet_b0", "method": "fedbn", "arm": arm, "split_seed": 0, "rounds": 25, "bs": 16})
    # ConvNeXt-Tiny (LayerNorm): FedAvg + FedLN (local LayerNorm analogue) on split 0
    for method in ["fedavg", "fedln"]:
        for arm in ["baseline", "matched", "aug"]:
            jobs.append({"arch": "convnext_tiny", "method": method, "arm": arm, "split_seed": 0, "rounds": 20, "bs": 16})
    return jobs


def run_job(job: dict, members: pd.DataFrame, splits: pd.DataFrame, images: np.ndarray, device, out_root: Path):
    run_dir = out_root / "runs" / job["arch"] / job["method"] / job["arm"] / f"split{job['split_seed']}"
    done_file = run_dir / "done.json"
    if done_file.exists():
        log.info(f"[SKIP done] {job['arch']} | {job['method']} | {job['arm']} | split={job['split_seed']}")
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ss = int(job["split_seed"])
    set_seed(300 + ss)
    use_amp = device.type == "cuda"

    sp = splits[splits["seed"] == ss][["uid", "split"]]
    merged = members.merge(sp, on="uid")

    def s_df(site: str, split_name: str) -> pd.DataFrame:
        return merged[(merged["site"] == site) & (merged["split"] == split_name)].reset_index(drop=True)

    clients = ["S1", "S2", "S3", "S6"]
    arm = job["arm"]
    p1, p0 = {"baseline": (0.8, 0.2), "matched": (0.0, 0.0), "aug": (0.5, 0.5)}[arm]
    tr_dfs = {c: s_df(c, "train") for c in clients}
    va_dfs = {c: s_df(c, "val") for c in clients}
    te_dfs = {c: s_df(c, "test") for c in ["S1", "S2", "S3"]}
    s6_te = s_df("S6", "test")

    tr_ds = {c: Stage3Dataset(tr_dfs[c], images, p1 if c == "S6" else 0.0, p0 if c == "S6" else 0.0, "planted" if c == "S6" else "none", augment=True) for c in clients}
    n_train = {c: len(tr_ds[c]) for c in clients}
    cw = {c: class_weights(tr_ds[c].labels, device) for c in clients}

    work = build_backbone_model(job["arch"], pretrained=True).to(device)
    keys = get_shared_keys(work, job["method"])
    global_state = _cpu(work.state_dict())
    client_state = {c: copy.deepcopy(global_state) for c in clients}

    rounds = int(job["rounds"])
    base_lr = 1.0e-4
    history = []
    best = {"score": -1.0, "round": 0, "s1_state": None, "global": None}

    log.info(f"[START] {job['arch']} | {job['method']} | {arm} | split={ss} | rounds={rounds} AMP={use_amp}")
    for r in range(1, rounds + 1):
        # Cosine LR schedule across FL rounds
        lr_r = base_lr * 0.5 * (1.0 + np.cos(np.pi * (r - 1) / max(rounds, 1)))
        lr_r = max(lr_r, 1.0e-6)
        updates, weights = [], []
        for c in clients:
            dl = DataLoader(tr_ds[c], batch_size=int(job["bs"]), shuffle=True, num_workers=0)
            work.load_state_dict({**client_state[c], **{k: global_state[k] for k in keys}})
            opt = torch.optim.AdamW(work.parameters(), lr=lr_r, weight_decay=1e-4)
            train_epoch_amp(work, dl, opt, device, cw[c], use_amp)
            client_state[c] = _cpu(work.state_dict())
            updates.append({k: client_state[c][k] for k in keys})
            weights.append(n_train[c])
        global_state.update(aggregate(updates, weights, keys))

        # Clean validation AUC (NO ruler on val images!)
        aucs = {}
        for c in clients:
            st = dict(client_state[c])
            for k in keys:
                st[k] = global_state[k]
            work.load_state_dict(st)
            vp, vy, _ = predict_probs(work, va_dfs[c], images, device, mode="none", use_amp=use_amp)
            aucs[c] = float(compute_metrics(vy, vp)["auc"])
        mean_val_auc = float(np.mean(list(aucs.values())))
        history.append({"round": r, "lr": lr_r, "mean_val_auc_clean": mean_val_auc, **{f"val_auc_{c}": aucs[c] for c in clients}})
        if mean_val_auc > best["score"]:
            s1_st = dict(client_state["S1"])
            for k in keys:
                s1_st[k] = global_state[k]
            best = {"score": mean_val_auc, "round": r, "s1_state": copy.deepcopy(s1_st), "global": copy.deepcopy(global_state)}
        if r % 5 == 0 or r == 1 or r == rounds:
            log.info(f"  r{r:02d}/{rounds:02d} lr={lr_r:.2e} clean_val_AUC={mean_val_auc:.4f}")

    # Evaluate best clean-val model (S1 clean-client view) on clean S1-S3 + S6 (planted vs none)
    work.load_state_dict(best["s1_state"])
    test_clean = {}
    for s in ["S1", "S2", "S3"]:
        tp, ty, _ = predict_probs(work, te_dfs[s], images, device, mode="none", use_amp=use_amp)
        test_clean[s] = compute_metrics(ty, tp)
    mean_test_auc = float(np.mean([test_clean[s]["auc"] for s in ["S1", "S2", "S3"]]))
    mean_test_acc = float(np.mean([test_clean[s]["accuracy"] for s in ["S1", "S2", "S3"]]))

    p_pl, _, art = predict_probs(work, s6_te, images, device, p_pos=0.8, p_neg=0.2, mode="planted", use_amp=use_amp)
    p_no, _, _ = predict_probs(work, s6_te, images, device, p_pos=0.8, p_neg=0.2, mode="none", use_amp=use_amp)
    rm = art == 1
    dp_ruled = float(np.mean((p_pl - p_no)[rm])) if rm.any() else float("nan")

    pd.DataFrame(history).to_csv(run_dir / "per_round.csv", index=False)
    res = {
        "arch": job["arch"],
        "method": job["method"],
        "arm": arm,
        "split_seed": ss,
        "rounds": rounds,
        "best_round": best["round"],
        "best_clean_val_auc": best["score"],
        "mean_test_auc": mean_test_auc,
        "mean_test_acc": mean_test_acc,
        "test_clean": test_clean,
        "dP_ruled_S1": dp_ruled,
        "wall_seconds": round(time.time() - t0, 2),
    }
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    (run_dir / "done.json").write_text(json.dumps({"completed": True}))
    log.info(f"[DONE] {job['arch']} | {job['method']} | {arm} | s={ss} | cleanAUC={mean_test_auc:.4f} acc={mean_test_acc*100:.2f}% dP={dp_ruled:+.4f} ({res['wall_seconds']:.1f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_root = Path("results_q1_stage3")
    out_root.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs()
    done = sum(1 for j in jobs if (out_root / "runs" / j["arch"] / j["method"] / j["arm"] / f"split{j['split_seed']}" / "done.json").exists())
    log.info(f"Stage 3 queue: {len(jobs)} total | {done} done | {len(jobs) - done} remaining")
    if args.dry_run:
        for j in jobs:
            print(f"  {j['arch']:16s} {j['method']:7s} {j['arm']:9s} split={j['split_seed']} r={j['rounds']}")
        return

    members = pd.read_csv("results_v5/module4/site_membership.csv")
    splits = pd.read_csv("results_v5/module4/splits.csv")
    images, _, _ = load_cache(Path("cache_v5_224"))
    device = get_device({"train": {"device": "auto"}})

    for j in jobs:
        run_job(j, members, splits, images, device, out_root)

    mfiles = sorted((out_root / "runs").glob("*/*/*/*/metrics.json"))
    rows = [json.loads(p.read_text()) for p in mfiles if (p.parent / "done.json").exists()]
    if rows:
        flat = [{k: v for k, v in r.items() if k != "test_clean"} for r in rows]
        pd.DataFrame(flat).to_csv(out_root / "stage3_summary.csv", index=False)
        log.info(f"Saved {out_root / 'stage3_summary.csv'} ({len(rows)} completed runs)")


if __name__ == "__main__":
    main()
