"""Run one module.

Data modules:      python scripts/run_module.py --module 1      (2, 3, 4, 5 the same way; --module data runs 1-5)
Training modules:  python scripts/run_module.py --module 6 --setup local --site S1 --seed 0
                   python scripts/run_module.py --module 6 --setup local --site all
                   python scripts/run_module.py --module 6 --setup central
                   python scripts/run_module.py --module 7              (central + site embedding)
                   python scripts/run_module.py --module 8              (FedAvg)
                   python scripts/run_module.py --module 9 --setup fedper|fedbn|ditto
Explanations:      python scripts/run_module.py --module 10 --setup fedbn --seed 0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sfx.utils.config import load_config  # noqa: E402
from sfx.utils.seed import set_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--module", required=True, help="1-10, or 'data' for 1-5")
    ap.add_argument("--setup", default=None, help="module 6: local|central ; module 9: fedper|fedbn|ditto ; module 10: any trained setup")
    ap.add_argument("--site", default="all", help="module 6 local: S1..S6 or all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="rebuild the Module 3 cache")
    ap.add_argument("--allow-overwrite", action="store_true", help="replace an existing run with the same name (default: refuse)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.allow_overwrite:
        cfg["project"]["allow_overwrite"] = True
    set_seed(cfg["project"]["seed"])

    mods = ["1", "2", "3", "4", "5"] if a.module == "data" else [a.module]
    for m in mods:
        print(f"\n===== MODULE {m} =====")
        if m in ("1", "2", "3", "4", "5"):
            from importlib import import_module
            path = {"1": "sfx.data.isic", "2": "sfx.data.masks", "3": "sfx.data.preprocess", "4": "sfx.data.sites", "5": "sfx.data.artifacts"}[m]
            getattr(import_module(path), f"run_module{m}")(cfg, force=a.force)
        elif m == "6":
            from sfx.data.dataset import site_names
            from sfx.train.setups import run_central, run_local
            setup = a.setup or "local"
            if setup == "central":
                run_central(cfg, a.seed)
            elif setup == "local":
                sites = site_names(cfg) if a.site == "all" else [a.site]
                for s in sites:
                    run_local(cfg, s, a.seed)
            else:
                raise SystemExit("Module 6 setups: local | central")
        elif m == "7":
            from sfx.train.setups import run_central
            run_central(cfg, a.seed, site_conditioned=True)
        elif m in ("8", "9"):
            from sfx.fl.engine import run_federated
            method = "fedavg" if m == "8" else a.setup
            if method not in ("fedavg", "fedper", "fedbn", "ditto"):
                raise SystemExit("Module 9 needs --setup fedper|fedbn|ditto")
            run_federated(cfg, method, a.seed)
        elif m == "10":
            from sfx.xai.probe import run_module10
            if not a.setup:
                raise SystemExit("Module 10 needs --setup <trained setup>, e.g. fedbn")
            run_module10(cfg, a.setup, a.seed)
        else:
            raise SystemExit(f"Unknown module {m}")


if __name__ == "__main__":
    main()
