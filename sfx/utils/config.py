from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path):
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    return cfg


def results_dir(cfg, module) -> Path:
    p = Path(cfg["project"]["results_dir"]) / f"module{module}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def runs_dir(cfg) -> Path:
    """Where trained runs are stored. project.runs_dir overrides the default <results_dir>/runs, so new experiments can
    live in their own folder and the baseline runs are never touched."""
    p = Path(cfg["project"].get("runs_dir") or Path(cfg["project"]["results_dir"]) / "runs")
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_dir(cfg) -> Path:
    p = Path(cfg["project"]["cache_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def explain_dir(cfg) -> Path:
    """Where Module 10 explanation outputs go (project.explain_dir overrides <results_dir>/module10)."""
    p = Path(cfg["project"].get("explain_dir") or results_dir(cfg, 10))
    p.mkdir(parents=True, exist_ok=True)
    return p
