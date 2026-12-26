"""Research demo (no extra packages): three pages.  Run:  .venv\\Scripts\\python.exe demo\\app.py  ->  http://127.0.0.1:8765
 1 Image Demo         upload image -> personalized S1/S2/S3 models (FedPer / FedBN), original vs SYNTHETIC-ruler image, probabilities, Grad-CAM, changes;
                      plus the global FedAvg-based models (baseline / AUG / control).
 2 Model Evaluation   five entries from SAVED test metrics (+ saved validation evidence for the FedPer/FedBN selection).
 3 Method Comparison  six ruler-suppression methods from saved study-2 evaluation (global FedAvg models with an S6 client).
Research prototype, CPU demo scale (128 px). NOT a medical device; no clinical validity. S1-S3 dataset partitions, S4-S6 simulated.
Nothing is trained here; missing checkpoints/metrics are reported as unavailable, never substituted."""
import base64
import glob
import io
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

S = 128
SELECTION_MARGIN = 0.03   # mean-validation-AUC gap needed to call a winner (about the training-seed spread of per-site AUC measured in study 2)
GLOBAL_MODELS = {"baseline (FedAvg + S6 client)": "results_v1/runs_s6client/fedavg_seed0/models/global.pt",
                 "AUG (decorrelating augmentation, global FedAvg)": "results_v2/runs_aug/fedavg_seed0/models/global.pt",
                 "control (FedAvg, no S6 client)": "results_v1/runs/fedavg_seed0/models/global.pt",
                 "[ConvNeXt-Tiny] FedAvg (160px)": "results_v4/runs/fedavg_seed0/models/global.pt",
                 "[ConvNeXt-Tiny] FedPer S1 (160px)": "results_v4/runs/fedper_seed0/models/client_S1.pt",
                 "[ConvNeXt-Tiny] Ditto S1 (160px)": "results_v4/runs/ditto_seed0/models/client_S1.pt",
                 "[ConvNeXt-Tiny 224px GPU] FedAvg": "results_v5/runs/fedavg_seed0/models/global.pt",
                 "[ConvNeXt-Tiny 224px GPU] FedPer S1": "results_v5/runs/fedper_seed0/models/client_S1.pt",
                 "[ConvNeXt-Tiny 224px GPU] Ditto S1": "results_v5/runs/ditto_seed0/models/client_S1.pt"}
_models = {}


def load(path):
    p = ROOT / path
    if not p.exists():
        return None
    if path not in _models:
        import torch
        torch.set_num_threads(4)
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        sd = ckpt.get("state_dict", ckpt)
        if any(k.startswith("_cn_features.") for k in sd):
            from sfx.models.resnet import SkinNet
            m = SkinNet(pretrained=False, n_sites=ckpt.get("n_sites", 0), site_dim=ckpt.get("site_dim", 8), backbone="convnext_tiny")
            m.load_state_dict(sd)
            m.eval()
            _models[path] = m
        else:
            from sfx.train.registry import load_model_file
            _models[path] = load_model_file(p)
    return _models[path]


def jload(path):
    p = ROOT / path
    return json.load(open(p)) if p.exists() else None


# ---------------- FedPer / FedBN selection (validation only) ----------------
def selection():
    import csv
    out = {"criterion": f"highest mean-over-sites validation ROC-AUC over training rounds (the checkpoint-selection score each run itself used); test data never used. "
                        f"A winner is declared only if the gap is >= {SELECTION_MARGIN} (about the training-seed spread of per-site AUC seen in this project); otherwise the selection is reported as inconclusive. One training seed only.",
           "val": {}, "winner": None, "status": "unavailable"}
    for m in ("fedper", "fedbn"):
        p = ROOT / f"results_v1/runs/{m}_seed0/history.csv"
        if p.exists():
            rows = list(csv.DictReader(open(p)))
            best = max(rows, key=lambda r: float(r["mean_val_auc"]))
            out["val"][m] = {"mean_val_auc": float(best["mean_val_auc"]), "round": int(best["round"]), "per_site_val_auc": {s: float(best[f"val_auc_{s}"]) for s in ("S1", "S2", "S3")}}
    if len(out["val"]) == 2:
        a, b = out["val"]["fedper"]["mean_val_auc"], out["val"]["fedbn"]["mean_val_auc"]
        out["gap"] = abs(a - b)
        if abs(a - b) >= SELECTION_MARGIN:
            out["winner"] = "fedper" if a > b else "fedbn"
            out["status"] = "selected"
        else:
            out["status"] = "inconclusive"
    return out


def personalized_aug_available():
    return [p for p in glob.glob(str(ROOT / "results_v*/runs_*aug*/fed*_seed0/models/client_S1.pt")) if "fedavg" not in p]


# ---------------- inference ----------------
def prep(img):
    """Same pipeline as training (sfx/data/preprocess.py): RGB, centre square crop, bilinear resize to 128, uint8. EXIF orientation is applied first."""
    from PIL import ImageOps
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    m = min(w, h)
    img = img.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m)).resize((S, S), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def add_ruler(arr):
    """-> (image with the deterministic SYNTHETIC ruler, boolean ruler mask). Fixed rng seed: identical for every model."""
    from sfx.data.artifacts import RENDERERS
    out, mask = RENDERERS["ruler"](arr.copy(), np.random.default_rng(3))
    return out, mask


V = 256   # display size


def png64(arr, size=V):
    b = io.BytesIO()
    Image.fromarray(arr).resize((size, size), Image.BILINEAR).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def tensor(arr):
    import torch
    from sfx.data.dataset import IMAGENET_MEAN, IMAGENET_STD
    return ((torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 255.0) - IMAGENET_MEAN) / IMAGENET_STD


def map_stats(h, region=None):
    """h: (S,S) Grad-CAM in [0,1] (min-max normalised, rectified) as returned by sfx.xai.gradcam.grad_cam."""
    blank = bool(h.max() <= 0)
    fr = np.ones(h.shape, bool)
    w = int(round(0.15 * h.shape[0]))
    fr[w:-w, w:-w] = False
    tot = float(h.sum())
    st = {"blank": blank, "frac_above_half": float((h >= 0.5).mean()), "border_enrichment": (float(h[fr].sum() / tot / fr.mean()) if tot > 0 else None)}
    if region is not None and region.any() and tot > 0:
        st["mass_in_ruler_over_area"] = float(h[region].sum() / tot / region.mean())
    warns = []
    if blank:
        warns.append("EMPTY: no positive evidence for the explained class - not a valid explanation")
    else:
        if st["frac_above_half"] > 0.6:
            warns.append("NEARLY UNIFORM: most pixels are strongly highlighted - weakly informative")
        if st["border_enrichment"] is not None and st["border_enrichment"] > 1.5:
            warns.append("EDGE-FOCUSED: attribution concentrated near the image border (background, vignette or artifact?)")
    st["warnings"] = warns
    return st


def heat_png(h):
    """Raw heatmap, opaque jet colormap on a fixed 0-1 scale (grey placeholder if the map is empty)."""
    from matplotlib import cm
    return png64((cm.jet(h)[..., :3] * 255).astype(np.uint8)) if h.max() > 0 else png64(np.full((S, S, 3), 235, np.uint8))


def layer_png(h):
    """RGBA overlay layer: jet colour, alpha proportional to the map (transparent where the map is ~0), so low values keep the image detail.
    The page composites it over the image with an opacity slider; nothing is outlined or thresholded."""
    from matplotlib import cm
    hv = np.asarray(Image.fromarray((np.clip(h, 0, 1) * 255).astype(np.uint8)).resize((V, V), Image.BICUBIC), dtype=np.float32) / 255.0
    rgba = np.zeros((V, V, 4), np.uint8)
    rgba[..., :3] = (cm.jet(hv)[..., :3] * 255).astype(np.uint8)
    rgba[..., 3] = (np.clip(hv * 1.5, 0, 1) * 255).astype(np.uint8)
    b = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def overlay_png(arr, h):
    """Flattened overlay (used by tests / export): same compositing as the page at opacity 0.45."""
    from matplotlib import cm
    base = np.asarray(Image.fromarray(arr).resize((V, V), Image.BILINEAR), dtype=np.float32)
    if h.max() <= 0:
        return png64(base.astype(np.uint8), V)
    hv = np.asarray(Image.fromarray((h * 255).astype(np.uint8)).resize((V, V), Image.BICUBIC), dtype=np.float32) / 255.0
    heat = cm.jet(hv)[..., :3] * 255
    a = (0.45 * np.clip(hv * 1.5, 0, 1))[..., None]
    return png64((base * (1 - a) + heat * a).astype(np.uint8), V)


LAYERS = {"layer4": "last residual stage (4x4 map at 128 px) - the layer used in all study results", "layer3": "previous stage (8x8 map at 128 px) - finer, exploratory, NOT used in the study"}


def grad_cam_layer(model, x, cls_idx, layer_mod):
    """Grad-CAM at an arbitrary layer with the same procedure as sfx.xai.gradcam.grad_cam (checked against it in tests)."""
    import torch
    import torch.nn.functional as F
    from sfx.xai.gradcam import normalize_maps
    was = model.training
    model.eval()
    store = {}
    hd = layer_mod.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    try:
        with torch.enable_grad():
            xx = x.detach().clone().requires_grad_(True)
            logits = model(xx, None)
            acts = store["a"]
            g = torch.autograd.grad(logits[:, cls_idx].sum(), acts)[0]
    finally:
        hd.remove()
        model.train(was)
    cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * acts).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    return normalize_maps(cam.detach())


def explain(model, arr, target, region=None, layer="layer4"):
    """Grad-CAM of `target` ('pred' = predicted class, 'malignant', 'benign'); real gradients, model in eval mode, ReLU, per-image min-max scaling,
    bilinear upsampling. layer4 = the project's reference `grad_cam`. Never uses labels."""
    import torch
    from sfx.xai.gradcam import grad_cam
    x = tensor(arr)[None]
    with torch.no_grad():
        p = torch.softmax(model(x, None), 1)[0]
    pred = int(p.argmax())
    cls = {"malignant": 1, "benign": 0}.get(target, pred)
    if layer == "layer3" and hasattr(model, "layer3"):
        h = grad_cam_layer(model, x, cls, model.layer3[-1])[0].numpy()
    else:
        h = grad_cam(model, x, None, target)[0].numpy()
    return {"p_benign": float(p[0]), "p_malignant": float(p[1]), "pred": "malignant" if pred == 1 else "benign", "explained": "malignant" if cls == 1 else "benign",
            "explained_conf": float(p[cls]), "heat": heat_png(h), "layer": layer_png(h), "stats": map_stats(h, region)}


def explain_both(model, arr, region=None, layer="layer4"):
    """Probabilities + Grad-CAM for BOTH classes (the page shows the predicted class by default and lets the user switch)."""
    mb, mm = explain(model, arr, "benign", region, layer), explain(model, arr, "malignant", region, layer)
    return {"p_benign": mb["p_benign"], "p_malignant": mb["p_malignant"], "pred": mb["pred"], "maps": {"benign": {k: mb[k] for k in ("explained_conf", "heat", "layer", "stats")},
                                                                                                     "malignant": {k: mm[k] for k in ("explained_conf", "heat", "layer", "stats")}}}


def pair(model, arr, arr2, mask2, layer="layer4"):
    a, b = explain_both(model, arr, mask2, layer), explain_both(model, arr2, mask2, layer)
    return {"available": True, "orig": a, "art": b, "d_signed": b["p_malignant"] - a["p_malignant"], "d_abs": abs(b["p_malignant"] - a["p_malignant"]), "changed": a["pred"] != b["pred"]}


PERFL_SETS = {"s6base": ("Trained WITH the S6 ruler client (baseline personalized FL)", "results_v1/runs_s6client/{m}_seed0"),
              "s6aug": ("Trained with the S6 ruler client + AUG (improved personalized FL)", "results_v3/runs_perfl_aug/{m}_seed0"),
              "nos6": ("Trained WITHOUT any S6 client (never exposed to the ruler)", "results_v1/runs/{m}_seed0")}
_LAST = {}


def personalized_path(mset, m, site):
    if m == "ditto" and mset == "s6base":
        return f"results_v3/runs_perfl_base/ditto_seed0/models/client_{site}.pt"
    return PERFL_SETS[mset][1].format(m=m) + f"/models/client_{site}.pt"


def classify(arr, layer="layer4", mset="s6base"):
    arr2, mask2 = add_ruler(arr)
    _LAST.update({"arr": arr})
    sel = selection()
    methods = [sel["winner"], "ditto"] if sel["winner"] else ["fedper", "fedbn", "ditto"]
    pers = []
    for site in ("S1", "S2", "S3"):
        for m in methods:
            path = personalized_path(mset, m, site)
            mod = load(path)
            e = {"method": m.upper(), "site": site, "path": path}
            e.update(pair(mod, arr, arr2, mask2, layer) if mod is not None else {"available": False, "reason": "checkpoint not found: " + path})
            pers.append(e)
    glob_res = {}
    for n, p in GLOBAL_MODELS.items():
        mod = load(p)
        glob_res[n] = pair(mod, arr, arr2, mask2, layer) if mod is not None else {"available": False, "reason": "checkpoint not found"}
    have_aug = all((ROOT / personalized_path("s6aug", m, "S1")).exists() for m in ("fedper", "fedbn"))
    return {"original": png64(arr), "ruler": png64(arr2), "layer": layer, "layer_desc": LAYERS[layer], "mset": mset, "mset_desc": PERFL_SETS[mset][0], "selection": sel,
            "personalized": pers, "global": glob_res,
            "compB": {"available": have_aug, "text": ("Personalized + AUG checkpoints exist (FedPer and FedBN, trained here with an S6 client; see the 'Personalized FL: Baseline vs Improved' page and the model-set selector above)." if have_aug else
                      "Personalized + AUG checkpoints are not available yet.")}}


def perfl_cams(site, layer="layer4"):
    """Baseline vs +AUG personalized models (FedPer and FedBN) of one site on the LAST analysed image (same ruler, same preprocessing)."""
    if "arr" not in _LAST:
        raise ValueError("analyse an image on the Image Demo page first")
    arr = _LAST["arr"]
    arr2, mask2 = add_ruler(arr)
    out = []
    for m in ("fedper", "fedbn", "ditto"):
        for mset, var in (("s6base", "baseline"), ("s6aug", "AUG")):
            path = personalized_path(mset, m, site)
            mod = load(path)
            e = {"family": m.upper(), "variant": var, "path": path}
            e.update(pair(mod, arr, arr2, mask2, layer) if mod is not None else {"available": False, "reason": "checkpoint not found: " + path})
            out.append(e)
    return {"site": site, "original": png64(arr), "ruler": png64(arr2), "models": out}


def perfl_results():
    p = ROOT / "results_v3/eval/perfl_results.json"
    if not p.exists():
        return {"available": False, "reason": "results_v3/eval/perfl_results.json not found: run scripts/evaluate_perfl.py after the personalized AUG runs finish"}
    return {"available": True, **json.load(open(p))}


# ---------------- saved-result tables ----------------
M_KEYS = ("auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "ece")


def entry_rows(name, metrics_path, meta_path, kind):
    """rows: one per site S1..S5 with TEST metrics; kind 'global' = the single shared model is evaluated per site, 'personalized' = own-site client model only."""
    mj = jload(metrics_path)
    if mj is None:
        return {"name": name, "available": False, "rows": []}
    rows = []
    for s in ("S1", "S2", "S3", "S4", "S5"):
        if kind == "global":
            tbs = mj["test_by_site"] if "test_by_site" in mj else next(iter(mj["by_client"].values()))["test_by_site"]
            m = tbs.get(s)
            model = "shared global model"
        else:
            bc = mj["by_client"].get(s)
            m = bc["test_by_site"].get(s) if bc else None
            model = f"client {s} personalized model" if s in mj["by_client"] else "N/A (no personalized model for this site)"
        rows.append({"site": s, "model": model, "n": m["n"] if m else None, **{k: (m.get(k) if m else None) for k in M_KEYS}})
    meta = jload(meta_path) or {}
    b = meta.get("budget", mj.get("budget", {})) or {}
    return {"name": name, "available": True, "rows": rows, "seed": mj.get("seed", 0), "train_seconds": meta.get("train_seconds"), "comm_bytes": b.get("communication_bytes"), "train_samples": b.get("train_samples"),
            "best_round": mj.get("best_round") or b.get("best_round"), "kind": kind}


def evaluation():
    sel = selection()
    ditto_metrics = "results_v1/runs/ditto_seed0/metrics.json" if (ROOT / "results_v1/runs/ditto_seed0/metrics.json").exists() else "results_v3/runs_perfl_base/ditto_seed0/metrics.json"
    ditto_meta = "results_v1/runs/ditto_seed0/run_meta.json" if (ROOT / "results_v1/runs/ditto_seed0/run_meta.json").exists() else "results_v3/runs_perfl_base/ditto_seed0/run_meta.json"
    E = [entry_rows("Centralized", "results_v1/runs/central_seed0/metrics.json", "results_v1/runs/central_seed0/run_meta.json", "global"),
         entry_rows("FedAvg", "results_v1/runs/fedavg_seed0/metrics.json", "results_v1/runs/fedavg_seed0/run_meta.json", "global"),
         entry_rows("FedPer", "results_v1/runs/fedper_seed0/metrics.json", "results_v1/runs/fedper_seed0/run_meta.json", "personalized"),
         entry_rows("FedBN", "results_v1/runs/fedbn_seed0/metrics.json", "results_v1/runs/fedbn_seed0/run_meta.json", "personalized"),
         entry_rows("Ditto", ditto_metrics, ditto_meta, "personalized")]
    if sel["winner"]:
        src = next(e for e in E if e["name"].lower() == sel["winner"])
        E.append({**src, "name": f"Best Personalized FL = {src['name']} (selected by validation; not a separate model)"})
    else:
        E.append({"name": "Best Personalized FL (FedPer vs FedBN): selection INCONCLUSIVE", "available": False, "rows": [], "note": f"validation gap {sel.get('gap', float('nan')):.3f} < {SELECTION_MARGIN}; no winner declared"})
    # FL / PL-specific metrics: Worst-Client AUC, Personalization Gain over FedAvg & Local, Convergence Speed
    import csv
    fl_m = []
    fedavg_s = {r["site"]: r["auc"] for r in E[1]["rows"]} if E[1]["available"] else {}
    loc_mj = jload("results_v1/runs/local_seed0/metrics.json") or {}
    local_s = {s: loc_mj[s]["test_by_site"][s]["auc"] for s in ("S1", "S2", "S3") if s in loc_mj}
    hist_paths = {
        "FedAvg": "results_v1/runs/fedavg_seed0/history.csv",
        "FedPer": "results_v1/runs/fedper_seed0/history.csv",
        "FedBN": "results_v1/runs/fedbn_seed0/history.csv",
        "Ditto": "results_v3/runs_perfl_base/ditto_seed0/history.csv",
    }
    for e in E:
        if e["name"] not in hist_paths or not e["available"]:
            continue
        aucs = [r["auc"] for r in e["rows"][:3] if r["auc"] is not None]
        hp = ROOT / hist_paths[e["name"]]
        best_r, conv_r = e.get("best_round"), None
        if hp.exists():
            rows = list(csv.DictReader(open(hp)))
            for r in rows:
                if float(r["mean_val_auc"]) >= 0.78:
                    conv_r = int(r["round"])
                    break
        s_map = {r["site"]: r["auc"] for r in e["rows"][:3] if r["auc"] is not None}
        g_fa = float(np.mean([s_map[s] - fedavg_s[s] for s in s_map if s in fedavg_s])) if fedavg_s else None
        g_loc = float(np.mean([s_map[s] - local_s[s] for s in s_map if s in local_s])) if local_s else None
        ex = (jload("results_v1/pl_extra_metrics.json") or {}).get(e["name"], {})
        fl_m.append({
            "method": e["name"],
            "worst_auc": float(min(aucs)) if aucs else None,
            "client_std": float(np.std(aucs)) if aucs else None,
            "gain_vs_fedavg": g_fa,
            "gain_vs_local": g_loc,
            "best_round": best_r,
            "rounds_to_078": conv_r,
            "brier": ex.get("brier"),
            "sens_at_90_spec": ex.get("sens_at_90_spec"),
            "flip_rate": ex.get("flip_rate"),
            "rand_gate": ex.get("rand_gate"),
        })
    convnext_v4 = []
    for label, path in [
        ("FedAvg (160px)", "results_v4/runs/fedavg_seed0/metrics.json"),
        ("FedPer (160px)", "results_v4/runs/fedper_seed0/metrics.json"),
        ("Ditto (160px)", "results_v4/runs/ditto_seed0/metrics.json"),
        ("Ditto + Aug (20r x 2ep, 160px)", "results_v4_aug/runs/ditto_seed0/metrics.json"),
    ]:
        mj = jload(path)
        if not mj:
            continue
        bc = mj.get("by_client", {})
        sites = [bc[s]["test_by_site"][s] for s in ("S1", "S2", "S3") if s in bc and s in bc[s].get("test_by_site", {})]
        if len(sites) == 3:
            convnext_v4.append({
                "method": label,
                "s1_acc": sites[0]["accuracy"], "s2_acc": sites[1]["accuracy"], "s3_acc": sites[2]["accuracy"],
                "mean_acc": float(np.mean([x["accuracy"] for x in sites])),
                "mean_bacc": float(np.mean([x["balanced_accuracy"] for x in sites])),
                "mean_auc": float(np.mean([x["auc"] for x in sites])),
            })
    v4_curves = {}
    for label, hp in [
        ("FedAvg", ROOT / "results_v4/runs/fedavg_seed0/history.csv"),
        ("FedPer", ROOT / "results_v4/runs/fedper_seed0/history.csv"),
        ("Ditto", ROOT / "results_v4/runs/ditto_seed0/history.csv"),
    ]:
        if hp.exists():
            v4_curves[label] = [float(r["mean_val_auc"]) * 100 for r in csv.DictReader(open(hp))]
    convnext_extra = jload("results_v4/convnext_extra_metrics.json") or {}
    convnext_v5 = []
    for label, path in [
        ("FedAvg (224px GPU)", "results_v5/runs/fedavg_seed0/metrics.json"),
        ("FedPer (224px GPU)", "results_v5/runs/fedper_seed0/metrics.json"),
        ("Ditto (224px GPU)", "results_v5/runs/ditto_seed0/metrics.json"),
    ]:
        mj = jload(path)
        if not mj:
            continue
        bc = mj.get("by_client", {})
        sites = [bc[s]["test_by_site"][s] for s in ("S1", "S2", "S3") if s in bc and s in bc[s].get("test_by_site", {})]
        if len(sites) == 3:
            convnext_v5.append({
                "method": label,
                "s1_acc": sites[0]["accuracy"], "s2_acc": sites[1]["accuracy"], "s3_acc": sites[2]["accuracy"],
                "mean_acc": float(np.mean([x["accuracy"] for x in sites])),
                "mean_bacc": float(np.mean([x["balanced_accuracy"] for x in sites])),
                "mean_auc": float(np.mean([x["auc"] for x in sites])),
            })
    return {"entries": E, "selection": sel, "fl_metrics": fl_m, "convnext_v4": convnext_v4, "convnext_v5": convnext_v5, "v4_curves": v4_curves, "convnext_extra": convnext_extra}


ARMS = [("Baseline FedAvg (+S6 client)", "baseline (FedAvg+S6)"), ("Prediction-only consistency", "pred-only SC"), ("Whole-map explanation consistency", "whole-map-expl. SC"),
        ("Localized explanation consistency", "localised-expl. SC"), ("SC-BN (BatchNorm-safe prediction consistency)", "SC-BN (BN-safe pred SC)"), ("AUG (decorrelating augmentation)", "AUG (decorrelating aug.)")]


def methods():
    out = {"rows": [], "seeds": []}
    R = {sd: jload(f"results_v2/eval/seed{sd}/results.json") for sd in (0, 1)}
    out["seeds"] = [sd for sd in (0, 1) if R[sd]]
    for label, key in ARMS:
        row = {"method": label, "per_seed": {}}
        for sd in (0, 1):
            r = R[sd]
            if not r or key not in r["objective1"]:
                row["per_seed"][sd] = None
                continue
            o, g = r["objective1"][key], r["guards"].get(key, {})
            base = r["objective1"]["baseline (FedAvg+S6)"]["dP_ruler_added"]["mean"]
            dp = o["dP_ruler_added"]["mean"]
            row["per_seed"][sd] = {"dP": dp, "dP_lo": o["dP_ruler_added"]["lo"], "dP_hi": o["dP_ruler_added"]["hi"], "reduction_vs_baseline_pct": None if key.startswith("baseline") else 100 * (1 - dp / base),
                                   "closure_pct": (o.get("closure_of_baseline_excess") or {}).get("point") * 100 if o.get("closure_of_baseline_excess") else None, "flip": o["flip_rate_ruler_removed"],
                                   "auc_clean": o["AUC"]["none"], "auc_planted": o["AUC"]["planted"], "auc_reversed": o["AUC"]["flipped"],
                                   "null_rate": g.get("null_rate_all"), "between_img_sim": g.get("between_image_similarity"), "border": g.get("border_enrichment"), "gc_ruler_mass": g.get("gradcam_ruler_mass_over_area_planted")}
        out["rows"].append(row)
    ctrl = {sd: R[sd]["objective1"]["control (no S6 client)"]["dP_ruler_added"]["mean"] for sd in (0, 1) if R[sd]}
    out["control_dP"] = ctrl
    aug8 = []
    for sd in range(8):
        mj = jload(f"results_v2/runs_aug/fedavg_seed{sd}/metrics.json")
        if not mj:
            continue
        c0 = next(iter(mj["by_client"].values()))
        tbs = c0["test_by_site"]
        ar = c0.get("artifact_reliance") or {}
        dp_info = ar.get("dP_only_images_with_artifact") or {}
        aug8.append({
            "seed": sd,
            "S1_auc": tbs.get("S1", {}).get("auc"),
            "S2_auc": tbs.get("S2", {}).get("auc"),
            "S3_auc": tbs.get("S3", {}).get("auc"),
            "S6_auc": tbs.get("S6", {}).get("auc"),
            "mean_auc": float(np.mean([tbs[s]["auc"] for s in ("S1", "S2", "S3") if s in tbs])),
            "mean_acc": float(np.mean([tbs[s]["accuracy"] for s in ("S1", "S2", "S3") if s in tbs])),
            "dP_ruler": dp_info.get("mean"),
            "flip": ar.get("pred_flip_rate_when_artifact_removed(images with artifact)"),
        })
    out["aug_8seeds"] = aug8
    return out


# ---------------- page ----------------
PAGE_FILE = Path(__file__).resolve().parent / "index.html"


def sanitize(o):
    """NaN/inf -> None so every API response is valid JSON (the page shows N/A, never 0)."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    return o


def jdump(o):
    return json.dumps(sanitize(o), allow_nan=False)


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        body = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlparse(self.path)
        try:
            if u.path == "/":
                return self._send(200, PAGE_FILE.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/eval":
                return self._send(200, jdump(evaluation()))
            if u.path == "/api/methods":
                return self._send(200, jdump(methods()))
            if u.path == "/api/perfl":
                return self._send(200, jdump(perfl_results()))
            if u.path == "/api/perfl_cams":
                q = parse_qs(u.query)
                lay = q.get("layer", ["layer4"])[0]
                return self._send(200, jdump(perfl_cams(q.get("site", ["S1"])[0], lay if lay in LAYERS else "layer4")))
            if u.path == "/api/samples":
                return self._send(200, jdump([str(p.relative_to(ROOT)).replace("\\", "/") for _, p in zip(range(8), (ROOT / "ISIC2019").rglob("*.jpg"))]))
        except Exception as e:
            traceback.print_exc()
            return self._send(200, jdump({"error": str(e)[:200]}))
        self._send(404, "not found", "text/plain")

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/api/classify":
            return self._send(404, "{}")
        try:
            n = int(self.headers.get("Content-Length", 0))
            data = self.rfile.read(n) if n else b""
            q = parse_qs(u.query)
            if q.get("sample"):
                sp = (ROOT / q["sample"][0]).resolve()
                if ROOT / "ISIC2019" not in sp.parents:
                    raise ValueError("sample outside ISIC2019")
                img = Image.open(sp)
            else:
                try:
                    img = Image.open(io.BytesIO(data))
                    img.load()
                except Exception:
                    raise ValueError("not a valid image file (use jpg/png)")
            lay = q.get("layer", ["layer4"])[0]
            ms = q.get("set", ["s6base"])[0]
            self._send(200, jdump(classify(prep(img), lay if lay in LAYERS else "layer4", ms if ms in PERFL_SETS else "s6base")))
        except Exception as e:
            traceback.print_exc()
            self._send(200, jdump({"error": str(e)[:200]}))


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"Demo at http://127.0.0.1:{port}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
