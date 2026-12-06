"""Where trained models live, and how later modules (explanations, divergence) get the model of a given site."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from sfx.models.resnet import SkinNet
from sfx.utils.config import runs_dir
from sfx.utils.io import load_json, save_json


def run_dir(cfg, setup: str, seed: int, create: bool = True) -> Path:
    p = runs_dir(cfg) / f"{setup}_seed{seed}"
    if create:
        (p / "models").mkdir(parents=True, exist_ok=True)
    return p


def save_model(path: Path, model: SkinNet) -> None:
    torch.save({"state_dict": model.state_dict(), "n_sites": model.n_sites, "site_dim": model.site_dim}, path)


def load_model_file(path: Path, device="cpu") -> SkinNet:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = SkinNet(pretrained=False, n_sites=ck["n_sites"], site_dim=ck["site_dim"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval()


def load_site_model(cfg, setup: str, seed: int, site: str, device="cpu") -> SkinNet:
    """The model that 'belongs' to `site` in this run: personalized client model if it exists, otherwise the shared model."""
    d = run_dir(cfg, setup, seed, create=False)
    for name in (f"client_{site}.pt", f"local_{site}.pt", "global.pt"):
        if (d / "models" / name).exists():
            return load_model_file(d / "models" / name, device)
    raise FileNotFoundError(f"No model for site {site} in {d}. Train it first (see README).")


def list_site_models(cfg, setup: str, seed: int) -> list:
    d = run_dir(cfg, setup, seed, create=False) / "models"
    sites = sorted({p.stem.split("_", 1)[1] for p in d.glob("client_*.pt")} | {p.stem.split("_", 1)[1] for p in d.glob("local_*.pt")})
    return sites
