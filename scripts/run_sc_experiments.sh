#!/bin/bash
# Selective-consistency experiment chain (CPU demo scale). Each step has its own disk guard; a step whose result exists is skipped.
# Order = priority: 1 SC-FedAvg  2 SC-FedBN  3 prediction-only ablation  4 baseline FedAvg+S6 seed 1  5 SC-FedAvg seed 1  6 Ditto (3 clients)
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
run() { # config jobs subdir tag seed
  $PY scripts/run_baselines_v1.py --config "$1" --jobs "$2" --runs-subdir "$3" --tag "$4" --seed "$5"
}
run configs/v1_cpu_s6client_sc.yaml          fedavg runs_s6client_sc          _sc            0
run configs/v1_cpu_s6client_sc.yaml          fedbn  runs_s6client_sc          _sc            0
run configs/v1_cpu_s6client_sc_predonly.yaml fedavg runs_s6client_sc_predonly _sc_predonly   0
run configs/v1_cpu_s6client.yaml             fedavg runs_s6client             _s6client      1
run configs/v1_cpu_s6client_sc.yaml          fedavg runs_s6client_sc          _sc            1
run configs/v1_cpu.yaml                      ditto  runs                      _ditto         0
echo "SC chain finished"
