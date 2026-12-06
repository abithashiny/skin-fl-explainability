#!/bin/bash
# Second training seed (split seed 1) for the central comparison: baseline FedAvg+S6, SC-region, SC prediction-only. Disk-guarded.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
run() { $PY scripts/run_baselines_v1.py --config "$1" --jobs fedavg --runs-subdir "$2" --tag "$3" --seed 1; }
run configs/v1_cpu_s6client.yaml            runs_s6client            _s6client_seed1
run configs/v1_cpu_s6client_sc_region.yaml  runs_s6client_sc_region  _sc_region_seed1
run configs/v1_cpu_s6client_sc_predonly.yaml runs_s6client_sc_predonly _sc_predonly_seed1
echo "seed-1 chain finished"
