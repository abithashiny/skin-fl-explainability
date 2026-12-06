"""Sequential seed-N baseline chain for the CPU demo config, with a disk-space guard.

    python scripts/run_baselines_v1.py --seed 0

Jobs run one after another (they all use every CPU core). Before each job the free space of the C: and D: drives is checked;
if either is below its limit the chain stops BEFORE starting the next job (a running job is never killed).
Status is written to results_v1/logs/chain_status.json, per-job logs to results_v1/logs/<job>.log.
A job whose result already exists is skipped (runs are never overwritten)."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
JOBS = [("central", ["--module", "6", "--setup", "central"], "central_seed{seed}/metrics.json"),
        ("fedavg", ["--module", "8"], "fedavg_seed{seed}/metrics.json"),
        ("local", ["--module", "6", "--setup", "local", "--site", "all"], "local_seed{seed}/models/local_S6.pt"),   # S6 = last site trained
        ("fedper", ["--module", "9", "--setup", "fedper"], "fedper_seed{seed}/metrics.json"),
        ("fedbn", ["--module", "9", "--setup", "fedbn"], "fedbn_seed{seed}/metrics.json"),
        ("ditto", ["--module", "9", "--setup", "ditto"], "ditto_seed{seed}/metrics.json")]


def free_gb(path: str) -> float:
    return shutil.disk_usage(path).free / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="configs/v1_cpu.yaml")
    ap.add_argument("--jobs", default="", help="comma list of jobs to run (default: all)")
    ap.add_argument("--results-root", default="results_v1", help="folder holding runs/logs (results_v2 for the second study)")
    ap.add_argument("--runs-subdir", default="runs", help="folder under results_v1 where this config stores runs (must match project.runs_dir)")
    ap.add_argument("--tag", default="", help="suffix for log/status file names")
    ap.add_argument("--min-c-gb", type=float, default=0.4)
    ap.add_argument("--min-d-gb", type=float, default=20.0)
    a = ap.parse_args()
    wanted = [j for j in a.jobs.split(",") if j]
    logs = ROOT / a.results_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    status = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": {}, "stopped_reason": None}

    def save():
        (logs / f"chain_status{a.tag}.json").write_text(json.dumps(status, indent=2))

    for name, args, done in JOBS:
        if wanted and name not in wanted:
            continue
        if (ROOT / a.results_root / a.runs_subdir / done.format(seed=a.seed)).exists():
            status["jobs"][name] = {"state": "skipped (result exists)"}
            save()
            continue
        c, d = free_gb("C:/"), free_gb(str(ROOT))
        if c < a.min_c_gb or d < a.min_d_gb:
            status["stopped_reason"] = f"low disk before '{name}': C: {c:.2f} GB (min {a.min_c_gb}), D: {d:.1f} GB (min {a.min_d_gb})"
            save()
            return
        status["jobs"][name] = {"state": "running", "started": time.strftime("%H:%M:%S"), "free_c_gb": round(c, 2), "free_d_gb": round(d, 1)}
        save()
        t = time.time()
        with open(logs / f"{name}{a.tag}_seed{a.seed}.log", "w", encoding="utf-8") as lf:
            rc = subprocess.call([PY, "scripts/run_module.py", "--config", a.config, "--seed", str(a.seed), *args], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
        status["jobs"][name].update({"state": "done" if rc == 0 else f"FAILED rc={rc}", "minutes": round((time.time() - t) / 60, 1)})
        save()
        if rc != 0:
            status["stopped_reason"] = f"job '{name}' failed (rc={rc}); see log"
            save()
            return
    status["stopped_reason"] = "all jobs finished"
    status["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()


if __name__ == "__main__":
    main()
