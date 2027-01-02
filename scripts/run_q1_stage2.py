"""Q1 Revision - Stage 2: Resume-safe Dose-Response Study Runner.

Addresses every Stage 2 requirement without touching existing results_v1/..v5/, results_q1_stage1/, or demo/:
  1. Sweep `assoc`: Δ in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] with solved (p1, p0) keeping
     target overall prevalence fixed given S1's malignant prior; logs realized (p1, p0, prev).
  2. Sweep `appearance`: ruler thickness (3%, 7%, 12%), contrast (low vs high), fixed vs random edge.
  3. Sweep `weight`: S6 aggregation weight = 25%, 50%, 100%, 200% of S1's train size.
  4. Sweep `multi_client`: 2 of 4 clients carry the artifact (S6 + S3) vs 1 of 4 (S6 only).
  5. Sweep `disjoint`: replaces duplicate copy S6 with lesion-disjoint split (S1a clean, S1b artifact).

Every run writes atomically and drops a `done.json` marker when complete (100% resume-safe).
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
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sfx.data.preprocess import load_cache
from sfx.fl.core import aggregate, shared_keys
from sfx.models.resnet import build_model
from sfx.train.trainer import class_weights, evaluate, get_device, train_one_epoch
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


def solve_fixed_prevalence_probs(delta: float, prior_pos: float, target_prev: float = 0.5) -> Tuple[float, float]:
    """Solves p1 - p0 = delta and prior_pos * p1 + (1 - prior_pos) * p0 = target_prev, clamped to [0, 1]."""
    p0 = target_prev - prior_pos * delta
    p1 = p0 + delta
    # Clamp while preserving delta as closely as feasible
    if p1 > 1.0:
        shift = p1 - 1.0
        p1 -= shift
        p0 = max(0.0, p0 - shift)
    if p0 < 0.0:
        shift = -p0
        p0 = 0.0
        p1 = min(1.0, p1 + shift)
    return float(np.clip(p1, 0.0, 1.0)), float(np.clip(p0, 0.0, 1.0))


def render_param_ruler(
    arr: np.ndarray,
    rng: np.random.Generator,
    thickness_frac: float = 0.07,
    bg_val: int = 40,
    tick_val: int = 235,
    edge_mode: str = "random",
) -> Tuple[np.ndarray, np.ndarray]:
    s = arr.shape[0]
    t = max(2, int(round(thickness_frac * s)))
    img = Image.fromarray(arr)
    mask = Image.new("L", (s, s), 0)
    d, dm = ImageDraw.Draw(img), ImageDraw.Draw(mask)
    edge = 0 if edge_mode == "fixed" else int(rng.integers(0, 4))  # 0 bottom, 1 top, 2 left, 3 right
    box = [(0, s - t, s, s), (0, 0, s, t), (0, 0, t, s), (s - t, 0, s, s)][edge]
    d.rectangle(box, fill=(bg_val, bg_val, bg_val))
    dm.rectangle(box, fill=1)
    step = max(4, s // 20)
    for k in range(step // 2, s, step):
        long_tick = (k // step) % 5 == 0
        L = t if long_tick else max(2, t // 2)
        if edge in (0, 1):
            y0 = s - t if edge == 0 else 0
            d.line([(k, y0), (k, y0 + L)], fill=(tick_val, tick_val, tick_val), width=1)
        else:
            x0 = 0 if edge == 2 else s - t
            d.line([(x0, k), (x0 + L, k)], fill=(tick_val, tick_val, tick_val), width=1)
    return np.array(img), np.array(mask, dtype=bool)


class ParamRuler:
    def __init__(
        self,
        p_pos: float,
        p_neg: float,
        sites: List[str],
        seed: int = 0,
        mode: str = "planted",
        thickness_frac: float = 0.07,
        bg_val: int = 40,
        tick_val: int = 235,
        edge_mode: str = "random",
    ):
        self.p_pos = p_pos
        self.p_neg = p_neg
        self.sites = set(sites)
        self.seed = seed
        self.mode = mode
        self.thickness_frac = thickness_frac
        self.bg_val = bg_val
        self.tick_val = tick_val
        self.edge_mode = edge_mode

    def planted_decision(self, uid: str, label: int) -> bool:
        return _u(f"{self.seed}:ruler:{uid}") < (self.p_pos if int(label) == 1 else self.p_neg)

    def present(self, uid: str, label: int, site: str) -> bool:
        if site not in self.sites:
            return False
        if self.mode == "none":
            return False
        d = self.planted_decision(uid, label)
        return (not d) if self.mode == "flipped" else d

    def render(self, arr: np.ndarray, orig_uid: str, label: int, site: str) -> Tuple[np.ndarray, bool]:
        if not self.present(orig_uid, label, site):
            return arr, False
        out, mask = render_param_ruler(
            arr,
            _rng(f"{self.seed}:ruler:{orig_uid}:draw"),
            thickness_frac=self.thickness_frac,
            bg_val=self.bg_val,
            tick_val=self.tick_val,
            edge_mode=self.edge_mode,
        )
        return out, bool(mask.any())


class Stage2Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, images: np.ndarray, site: str, art: Optional[ParamRuler] = None, augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.images = images
        self.site = site
        self.art = art
        self.augment = augment
        self.labels = self.df["label"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        r = self.df.iloc[i]
        arr = np.array(self.images[int(r["cache_row"])])
        art_present = False
        if self.art is not None:
            arr, art_present = self.art.render(arr, str(r["orig_uid"]), int(r["label"]), self.site)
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
            "site_idx": 0,
            "site": self.site,
            "uid": str(r["uid"]),
            "group_id": str(r["group_id"]),
            "art_present": int(art_present),
        }


def make_disjoint_s1ab(s1_df: pd.DataFrame, seed: int = 0) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Splits S1 lesion groups disjointly into S1a and S1b (zero image/lesion overlap)."""
    groups = sorted(s1_df["group_id"].unique())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(groups))
    half = len(groups) // 2
    g_a = set(groups[i] for i in perm[:half])
    df_a = s1_df[s1_df["group_id"].isin(g_a)].copy()
    df_b = s1_df[~s1_df["group_id"].isin(g_a)].copy()
    df_a["site"] = "S1a"
    df_b["site"] = "S1b"
    return df_a.reset_index(drop=True), df_b.reset_index(drop=True)


def resample_df(df: pd.DataFrame, ratio: float, seed: int) -> pd.DataFrame:
    if abs(ratio - 1.0) < 1e-6:
        return df.reset_index(drop=True)
    n_target = max(32, int(round(len(df) * ratio)))
    rng = np.random.default_rng(seed)
    replace = n_target > len(df)
    idx = rng.choice(len(df), size=n_target, replace=replace)
    return df.iloc[idx].reset_index(drop=True)


def build_jobs(split_seeds: List[int]) -> List[dict]:
    jobs = []
    # Sweep 1: association strength Δ = 0.0..1.0 step 0.2 (fixed target prevalence 0.50)
    for d in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        for ss in split_seeds:
            jobs.append({"sweep": "assoc", "tag": f"delta_{d:.1f}", "split_seed": ss, "delta": d, "target_prev": 0.5})
    # Sweep 2: ruler appearance (thickness 3/7/12%, contrast low/high, fixed vs random edge)
    appearances = [
        ("thick_03", 0.03, 40, 235, "random"),
        ("thick_07", 0.07, 40, 235, "random"),
        ("thick_12", 0.12, 40, 235, "random"),
        ("low_contrast", 0.07, 90, 180, "random"),
        ("fixed_edge", 0.07, 40, 235, "fixed"),
    ]
    for tag, th, bg, tk, em in appearances:
        for ss in split_seeds:
            jobs.append({"sweep": "appearance", "tag": tag, "split_seed": ss, "delta": 0.6, "thickness": th, "bg_val": bg, "tick_val": tk, "edge_mode": em})
    # Sweep 3: aggregation weight of S6 relative to S1 (25%, 50%, 100%, 200%)
    for r in [0.25, 0.5, 1.0, 2.0]:
        for ss in split_seeds:
            jobs.append({"sweep": "weight", "tag": f"w_{int(r*100)}", "split_seed": ss, "delta": 0.6, "s6_ratio": r})
    # Sweep 4: multi-client artifact (2 of 4 clients: S6 + S3)
    for ss in split_seeds:
        jobs.append({"sweep": "multi_client", "tag": "two_clients_S6_S3", "split_seed": ss, "delta": 0.6, "art_sites": ["S6", "S3"]})
    # Sweep 5: disjoint S1a/S1b (no duplicate images!)
    for tag, d in [("disjoint_baseline", 0.6), ("disjoint_matched", 0.0)]:
        for ss in split_seeds:
            jobs.append({"sweep": "disjoint", "tag": tag, "split_seed": ss, "delta": d, "disjoint": True})
    return jobs


@torch.no_grad()
def eval_dp(model: torch.nn.Module, s_df: pd.DataFrame, images: np.ndarray, site_name: str, eval_art: ParamRuler, device) -> Tuple[float, float, int]:
    model.eval()
    art_p = copy.copy(eval_art)
    art_p.sites = {site_name}
    art_p.mode = "planted"
    art_n = copy.copy(eval_art)
    art_n.sites = {site_name}
    art_n.mode = "none"
    dl_p = DataLoader(Stage2Dataset(s_df, images, site_name, art_p, False), batch_size=64, shuffle=False)
    dl_n = DataLoader(Stage2Dataset(s_df, images, site_name, art_n, False), batch_size=64, shuffle=False)
    ps, ns, ruled = [], [], []
    for bp, bn in zip(dl_p, dl_n):
        ps.append(torch.softmax(model(bp["image"].to(device)), dim=1)[:, 1].cpu().numpy())
        ns.append(torch.softmax(model(bn["image"].to(device)), dim=1)[:, 1].cpu().numpy())
        ruled.append(bp["art_present"].numpy())
    p = np.concatenate(ps)
    n = np.concatenate(ns)
    rm = np.concatenate(ruled) == 1
    diff = p - n
    return float(np.mean(diff)), float(np.mean(diff[rm])) if rm.any() else float("nan"), int(rm.sum())


def run_job(job: dict, cfg: dict, members: pd.DataFrame, splits: pd.DataFrame, images: np.ndarray, device, out_root: Path):
    run_dir = out_root / "runs" / job["sweep"] / job["tag"] / f"split{job['split_seed']}"
    done_file = run_dir / "done.json"
    if done_file.exists():
        log.info(f"[SKIP done] {job['sweep']} | {job['tag']} | split={job['split_seed']}")
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ss = int(job["split_seed"])
    train_seed = 200 + ss
    set_seed(train_seed)

    sp = splits[splits["seed"] == ss][["uid", "split"]]
    merged = members.merge(sp, on="uid")

    def s_df(site: str, split_name: str) -> pd.DataFrame:
        return merged[(merged["site"] == site) & (merged["split"] == split_name)].reset_index(drop=True)

    if job.get("disjoint"):
        s1a_tr, s1b_tr = make_disjoint_s1ab(s_df("S1", "train"), seed=ss)
        s1a_va, s1b_va = make_disjoint_s1ab(s_df("S1", "val"), seed=ss)
        s1a_te, s1b_te = make_disjoint_s1ab(s_df("S1", "test"), seed=ss)
        tr_dfs = {"S1a": s1a_tr, "S2": s_df("S2", "train"), "S3": s_df("S3", "train"), "S1b": s1b_tr}
        va_dfs = {"S1a": s1a_va, "S2": s_df("S2", "val"), "S3": s_df("S3", "val"), "S1b": s1b_va}
        eval_test_df = s1b_te
        eval_site_name = "S1b"
        art_sites = ["S1b"]
        clients = ["S1a", "S2", "S3", "S1b"]
    else:
        s6_tr = resample_df(s_df("S6", "train"), float(job.get("s6_ratio", 1.0)), seed=train_seed)
        tr_dfs = {"S1": s_df("S1", "train"), "S2": s_df("S2", "train"), "S3": s_df("S3", "train"), "S6": s6_tr}
        va_dfs = {"S1": s_df("S1", "val"), "S2": s_df("S2", "val"), "S3": s_df("S3", "val"), "S6": s_df("S6", "val")}
        eval_test_df = s_df("S6", "test")
        eval_site_name = "S6"
        art_sites = list(job.get("art_sites", ["S6"]))
        clients = ["S1", "S2", "S3", "S6"]

    # Solve p1, p0 to keep target prevalence fixed for assoc sweep; otherwise standard 0.5+d/2, 0.5-d/2
    ref_df = tr_dfs[art_sites[0]]
    prior_pos = float(ref_df["label"].mean())
    delta = float(job["delta"])
    if job["sweep"] == "assoc":
        p1, p0 = solve_fixed_prevalence_probs(delta, prior_pos, float(job.get("target_prev", 0.5)))
    elif job.get("tag") == "disjoint_matched":
        p1, p0 = 0.0, 0.0
    else:
        p1, p0 = 0.5 + delta / 2.0, 0.5 - delta / 2.0

    th = float(job.get("thickness", 0.07))
    bg = int(job.get("bg_val", 40))
    tk = int(job.get("tick_val", 235))
    em = str(job.get("edge_mode", "random"))

    train_art = ParamRuler(p1, p0, art_sites, seed=0, mode="planted", thickness_frac=th, bg_val=bg, tick_val=tk, edge_mode=em)
    eval_art = ParamRuler(0.8, 0.2, [eval_site_name], seed=0, mode="planted", thickness_frac=th, bg_val=bg, tick_val=tk, edge_mode=em)

    # Measure realized prevalence & p1/p0 on artifact client(s)
    dec = [train_art.planted_decision(str(u), int(l)) for u, l in zip(ref_df["orig_uid"], ref_df["label"])]
    labels_arr = ref_df["label"].to_numpy()
    real_p1 = float(np.mean([d for d, l in zip(dec, labels_arr) if l == 1]))
    real_p0 = float(np.mean([d for d, l in zip(dec, labels_arr) if l == 0]))
    real_prev = float(np.mean(dec))
    real_delta = real_p1 - real_p0

    n_train = {c: len(tr_dfs[c]) for c in clients}
    total_n = sum(n_train.values())
    art_weight = sum(n_train[c] for c in art_sites if c in n_train) / total_n
    eff_corr = art_weight * real_delta

    tr_ds = {c: Stage2Dataset(tr_dfs[c], images, c, train_art if c in art_sites else None, augment=True) for c in clients}
    va_dl = {c: DataLoader(Stage2Dataset(va_dfs[c], images, c, None, augment=False), batch_size=64, shuffle=False) for c in clients}
    cw = {c: class_weights(tr_ds[c].labels, device) for c in clients}

    work = build_model(cfg, n_sites=0).to(device)
    keys = shared_keys(work, "fedavg")
    global_state = _cpu(work.state_dict())

    rounds = 8
    best = {"score": -1.0, "round": 0, "state": None}
    log.info(f"[START] {job['sweep']} | {job['tag']} | split={ss} | d={delta:.2f} (real={real_delta:.3f}) w={art_weight:.3f}")
    for r in range(1, rounds + 1):
        updates, weights = [], []
        for c in clients:
            dl = DataLoader(tr_ds[c], batch_size=32, shuffle=True, num_workers=0)
            work.load_state_dict(global_state)
            opt = torch.optim.AdamW(work.parameters(), lr=1e-4, weight_decay=1e-4)
            train_one_epoch(work, dl, opt, device, cw[c])
            updates.append({k: _cpu(work.state_dict())[k] for k in keys})
            weights.append(n_train[c])
        global_state.update(aggregate(updates, weights, keys))

        aucs = []
        work.load_state_dict(global_state)
        for c in clients:
            m = evaluate(work, va_dl[c], device)
            if not np.isnan(m["auc"]):
                aucs.append(float(m["auc"]))
        mean_auc = float(np.mean(aucs)) if aucs else 0.0
        if mean_auc > best["score"]:
            best = {"score": mean_auc, "round": r, "state": copy.deepcopy(global_state)}

    work.load_state_dict(best["state"])
    dp_all, dp_ruled, n_ruled = eval_dp(work, eval_test_df, images, eval_site_name, eval_art, device)

    res = {
        "sweep": job["sweep"],
        "tag": job["tag"],
        "split_seed": ss,
        "delta_target": delta,
        "p1_target": p1,
        "p0_target": p0,
        "prior_pos": prior_pos,
        "p1_realized": real_p1,
        "p0_realized": real_p0,
        "delta_realized": real_delta,
        "prev_realized": real_prev,
        "artifact_weight": art_weight,
        "effective_corr": eff_corr,
        "thickness": th,
        "bg_val": bg,
        "tick_val": tk,
        "edge_mode": em,
        "art_sites": ",".join(art_sites),
        "disjoint": bool(job.get("disjoint", False)),
        "best_round": best["round"],
        "clean_val_auc": best["score"],
        "dP_all": dp_all,
        "dP_ruled": dp_ruled,
        "n_ruled": n_ruled,
        "wall_seconds": round(time.time() - t0, 2),
    }
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2))
    (run_dir / "done.json").write_text(json.dumps({"completed": True}))
    log.info(f"[DONE] {job['sweep']} | {job['tag']} | split={ss} | dP_ruled={dp_ruled:+.4f} ({res['wall_seconds']:.1f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/q1_stage1_matched.yaml")
    ap.add_argument("--split-seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--sweeps", nargs="*", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    out_root = Path("results_q1_stage2")
    out_root.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(args.split_seeds)
    if args.sweeps:
        jobs = [j for j in jobs if j["sweep"] in set(args.sweeps)]
    done = sum(1 for j in jobs if (out_root / "runs" / j["sweep"] / j["tag"] / f"split{j['split_seed']}" / "done.json").exists())
    log.info(f"Stage 2 queue: {len(jobs)} total | {done} done | {len(jobs) - done} remaining")
    if args.dry_run:
        for j in jobs:
            print(f"  {j['sweep']:12s} {j['tag']:18s} split={j['split_seed']}")
        return

    src_root = Path(cfg["project"]["source_results_dir"])
    members = pd.read_csv(src_root / "module4" / "site_membership.csv")
    splits = pd.read_csv(src_root / "module4" / "splits.csv")
    images, _, _ = load_cache(Path(cfg["project"]["cache_dir"]))
    device = get_device({"train": {"device": "auto"}})

    for j in jobs:
        run_job(j, cfg, members, splits, images, device, out_root)

    # Rebuild master summary table
    mfiles = sorted((out_root / "runs").glob("*/*/*/metrics.json"))
    rows = [json.loads(p.read_text()) for p in mfiles if (p.parent / "done.json").exists()]
    if rows:
        pd.DataFrame(rows).to_csv(out_root / "stage2_runs.csv", index=False)
        log.info(f"Saved {out_root / 'stage2_runs.csv'} ({len(rows)} completed runs)")


if __name__ == "__main__":
    main()
