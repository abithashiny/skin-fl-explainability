"""MODULE 5: planted, label-correlated artifacts (the "bad differences" with known ground truth).

A PlantedArtifact decides, per image, whether the artifact is present. The decision is a fixed function of
(image id, label, seed), so an image always gets the same decision in every epoch and every run:
    P(artifact | malignant) = p_pos      P(artifact | benign) = p_neg     (defaults 0.8 / 0.2)
Kinds: ruler | ink_marker | vignette | color_cast.   (color_cast has no localized mask.)
mode:  planted (normal) | none (artifact removed: the clean copy) | flipped (decision inverted; the strongest reliance test)."""
from __future__ import annotations

import hashlib
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

KINDS = ("ruler", "ink_marker", "vignette", "color_cast")


def _u(key: str) -> float:
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 2 ** 32


def _rng(key: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[8:16], 16))


def render_ruler(arr: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    s = arr.shape[0]
    t = max(3, int(round(0.07 * s)))
    img = Image.fromarray(arr)
    mask = Image.new("L", (s, s), 0)
    d, dm = ImageDraw.Draw(img), ImageDraw.Draw(mask)
    edge = int(rng.integers(0, 4))   # 0 bottom, 1 top, 2 left, 3 right
    box = [(0, s - t, s, s), (0, 0, s, t), (0, 0, t, s), (s - t, 0, s, s)][edge]
    d.rectangle(box, fill=(40, 40, 40))
    dm.rectangle(box, fill=1)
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
    return np.array(img), np.array(mask, dtype=bool)


def render_ink_marker(arr: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    s = arr.shape[0]
    img = Image.fromarray(arr)
    mask = Image.new("L", (s, s), 0)
    d, dm = ImageDraw.Draw(img), ImageDraw.Draw(mask)
    cx, cy = s / 2 + rng.uniform(-0.05, 0.05) * s, s / 2 + rng.uniform(-0.05, 0.05) * s
    r = 0.40 * s
    w = max(2, s // 56)
    start = float(rng.uniform(0, 360))
    d.arc([cx - r, cy - r, cx + r, cy + r], start, start + 250, fill=(70, 40, 150), width=w)
    dm.arc([cx - r, cy - r, cx + r, cy + r], start, start + 250, fill=1, width=w)
    return np.array(img), np.array(mask, dtype=bool)


def render_vignette(arr: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    s = arr.shape[0]
    yy, xx = np.mgrid[0:s, 0:s]
    r = np.sqrt((xx - (s - 1) / 2) ** 2 + (yy - (s - 1) / 2) ** 2) / (s / 2)
    factor = np.clip(1.0 - 2.2 * np.clip(r - 0.80, 0, None), 0.0, 1.0)
    out = (arr.astype(np.float32) * factor[..., None]).astype(np.uint8)
    return out, factor < 0.7


def render_color_cast(arr: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    gains = np.array([1.12, 1.0, 0.82], dtype=np.float32)
    out = np.clip(arr.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    return out, np.zeros(arr.shape[:2], dtype=bool)


RENDERERS = {"ruler": render_ruler, "ink_marker": render_ink_marker, "vignette": render_vignette, "color_cast": render_color_cast}


class PlantedArtifact:
    def __init__(self, kind: str = "ruler", sites: Iterable[str] = ("S6",), p_pos: float = 0.8, p_neg: float = 0.2,
                 seed: int = 0, mode: str = "planted"):
        if kind not in RENDERERS:
            raise ValueError(f"kind must be one of {KINDS}")
        if mode not in ("planted", "none", "flipped"):
            raise ValueError("mode must be planted, none or flipped")
        self.kind, self.sites, self.p_pos, self.p_neg, self.seed, self.mode = kind, set(sites), p_pos, p_neg, seed, mode

    def with_mode(self, mode: str) -> "PlantedArtifact":
        return PlantedArtifact(self.kind, self.sites, self.p_pos, self.p_neg, self.seed, mode)

    def planted_decision(self, uid: str, label: int) -> bool:
        """Is the artifact planted in this image (mode-independent)? Uses the base uid so S6 copies match their source image."""
        return _u(f"{self.seed}:{self.kind}:{uid}") < (self.p_pos if int(label) == 1 else self.p_neg)

    def present(self, uid: str, label: int, site: Optional[str] = None) -> bool:
        if site is not None and site not in self.sites:
            return False
        if self.mode == "none":
            return False
        d = self.planted_decision(uid, label)
        return (not d) if self.mode == "flipped" else d

    def render(self, arr: np.ndarray, meta: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """(image with artifact if present, boolean mask of artifact pixels)."""
        none = np.zeros(arr.shape[:2], dtype=bool)
        if not self.present(meta["uid"], meta["label"], meta.get("site")):
            return arr, none
        return RENDERERS[self.kind](arr, _rng(f"{self.seed}:{self.kind}:{meta['uid']}:draw"))

    def __call__(self, arr: np.ndarray, meta: Dict) -> np.ndarray:
        return self.render(arr, meta)[0]


def measure_correlation(rows, artifact: PlantedArtifact) -> Dict[str, float]:
    """rows: iterable of (uid, label). Returns the achieved P(artifact | class) in the planted mode."""
    rows = list(rows)   # rows may be a one-shot iterator (e.g. zip); it is read twice below
    pos = [artifact.planted_decision(u, l) for u, l in rows if int(l) == 1]
    neg = [artifact.planted_decision(u, l) for u, l in rows if int(l) == 0]
    return {"p_artifact_given_malignant": float(np.mean(pos)) if pos else float("nan"),
            "p_artifact_given_benign": float(np.mean(neg)) if neg else float("nan"),
            "n_malignant": len(pos), "n_benign": len(neg)}


def build_artifact(cfg, mode: str = "planted") -> PlantedArtifact:
    a = cfg["artifact"]
    return PlantedArtifact(a.get("kind", "ruler"), [a.get("site", "S6")], a.get("p_malignant", 0.8), a.get("p_benign", 0.2), a.get("seed", 0), mode)


class MovedRng:
    """Makes render_ruler pick the perpendicular edge: bottom->left, top->right, left->bottom, right->top (edge = first integer draw)."""
    def __init__(self, rng):
        self.edge = (int(rng.integers(0, 4)) + 2) % 4

    def integers(self, lo, hi):
        return self.edge


class MovedRuler(PlantedArtifact):
    """Same decision rule and drawing as 'planted', but the ruler is on the perpendicular edge (same size/shape; overlaps the
    original position only at the image corner). Used for the 'moved' condition and as a training-time nuisance variant."""
    def render(self, arr, meta):
        none = np.zeros(arr.shape[:2], dtype=bool)
        if not self.present(meta["uid"], meta["label"], meta.get("site")):
            return arr, none
        return RENDERERS["ruler"](arr, MovedRng(_rng(f"{self.seed}:{self.kind}:{meta['uid']}:draw")))


def build_moved_artifact(cfg) -> "MovedRuler":
    a = cfg["artifact"]
    return MovedRuler(a.get("kind", "ruler"), [a.get("site", "S6")], a.get("p_malignant", 0.8), a.get("p_benign", 0.2), a.get("seed", 0), "planted")


def run_module5(cfg, force: bool = False):
    import pandas as pd
    from sfx.data.preprocess import load_cache
    from sfx.utils.config import cache_dir, results_dir
    from sfx.utils.io import save_json
    from sfx.utils.log import get_logger
    from sfx.viz import save_image_grid

    log = get_logger()
    out = results_dir(cfg, 5)
    members = pd.read_csv(results_dir(cfg, 4) / "site_membership.csv")
    site = cfg["artifact"].get("site", "S6")
    sub = members[members["site"] == site]
    if sub.empty:
        raise SystemExit(f"Module 5: site {site} not found. Run Module 4 with an `artifact:` site defined.")
    art = build_artifact(cfg)
    sub = sub.assign(artifact_planted=[art.planted_decision(o, l) for o, l in zip(sub["orig_uid"], sub["label"])])
    sub[["uid", "orig_uid", "label", "artifact_planted"]].to_csv(out / "artifact_assignment.csv", index=False)
    corr = measure_correlation(zip(sub["orig_uid"], sub["label"]), art)
    corr.update({"kind": art.kind, "site": site, "target_p_malignant": art.p_pos, "target_p_benign": art.p_neg})
    save_json(corr, out / "correlation.json")
    log.info(f"{site}: P(artifact|malignant)={corr['p_artifact_given_malignant']:.3f}  P(artifact|benign)={corr['p_artifact_given_benign']:.3f}  (targets {art.p_pos}/{art.p_neg})")

    images, _, index = load_cache(cache_dir(cfg))
    pick = sub[sub["artifact_planted"]].head(6)
    items = []
    for _, r in pick.iterrows():
        clean = np.array(images[int(r["cache_row"])])
        marked, amask = art.render(clean, {"uid": r["orig_uid"], "label": int(r["label"]), "site": site})
        items += [(clean, None, None, f"clean y={int(r['label'])}"), (marked, None, amask, "with artifact (yellow = artifact pixels)")]
    save_image_grid(items, out / "artifact_examples.png", ncols=4, title=f"planted artifact: {art.kind}")
    log.info(f"Module 5 done -> {out}")
    return corr
