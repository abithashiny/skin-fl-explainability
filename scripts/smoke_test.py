"""CPU smoke test on the REAL (demo-scale) data: 2 epochs/rounds, 3 batches each. Takes about 5 minutes.
Checks that data, labels, models, budgets, run metadata and the new metric fields all work before any long run.
    python scripts/smoke_test.py                 # uses configs/v1_cpu.yaml (build the data first: run_module.py --module data)
Outputs go to results_v1/smoke_runs (separate from real runs); re-running replaces them."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sfx.fl.engine import run_federated
from sfx.train.setups import run_central, run_local
from sfx.utils.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v1_cpu.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    root = Path(cfg["project"]["results_dir"])
    cfg["project"].update({"runs_dir": str(root / "smoke_runs"), "explain_dir": str(root / "smoke_explain"), "allow_overwrite": True})
    cfg["train"].update({"epochs": 2, "max_batches": 3})
    cfg["fl"].update({"rounds": 2, "max_batches": 3})
    for name, fn in (("central", lambda: run_central(cfg, 0)), ("fedavg", lambda: run_federated(cfg, "fedavg", 0)), ("local S1", lambda: run_local(cfg, "S1", 0))):
        t = time.time()
        r = fn()
        b = r["budget"]
        print(f"SMOKE OK  {name:9s} {time.time() - t:6.1f}s  samples={b['train_samples']}  comm_bytes={b['communication_bytes']}")
    print("smoke test passed (these tiny runs say nothing about model quality)")


if __name__ == "__main__":
    main()
