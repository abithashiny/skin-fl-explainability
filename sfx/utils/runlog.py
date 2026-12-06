"""Run bookkeeping: overwrite protection, config snapshot, training budget, timing, environment.
Every training run writes <run_dir>/run_meta.json so a result can always be traced back to its settings."""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Optional

from sfx.utils.io import save_json

SELECTION_CRITERION = "mean over sites of validation ROC-AUC (balanced accuracy if a site has one class); test data never used"


class RunExists(RuntimeError):
    pass


def guard_overwrite(cfg, target: Path, what: str = "run") -> None:
    """Refuse to silently overwrite an earlier result. Set project.allow_overwrite: true (or choose another
    project.runs_dir) if you really want to replace it."""
    if Path(target).exists() and not cfg.get("project", {}).get("allow_overwrite", False):
        raise RunExists(f"{what} already exists: {target}. Not overwriting. Use another project.runs_dir / seed, or set project.allow_overwrite: true.")


def _env() -> dict:
    import numpy
    import pandas
    import torch
    import torchvision
    return {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "numpy": numpy.__version__, "pandas": pandas.__version__,
            "cuda": bool(torch.cuda.is_available()), "torch_threads": torch.get_num_threads()}


class RunTimer:
    def __init__(self):
        self.t0 = time.time()

    @property
    def seconds(self) -> float:
        return round(time.time() - self.t0, 2)


def write_run_meta(cfg, path, setup: str, seed: int, timer: RunTimer, device, budget: dict, extra: Optional[dict] = None) -> dict:
    """path: the run_meta json file to write. budget: e.g. {'train_samples': .., 'optimizer_steps': .., 'epochs_or_rounds': .., 'communication_bytes': ..}"""
    cfg_snapshot = json.loads(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, default=str))
    meta = {"setup": setup, "seed": seed, "device": str(device), "train_seconds": timer.seconds,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "selection_criterion": SELECTION_CRITERION,
            "budget": budget, "config": cfg_snapshot, "environment": _env()}
    if extra:
        meta.update(extra)
    save_json(meta, path)
    return meta
