#!/bin/bash
# STUDY 2 chain (CPU demo scale, sequential, disk-guarded). Outputs under results_v2/. A run whose result exists is skipped.
# Priority order: new methods (seed 0) -> missing control (seed 1) -> new methods (seed 1) -> training-noise floor (split seed 0, training seeds 10 and 11)
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
run() { # config runs_subdir tag seed [method=fedavg]
  $PY scripts/run_baselines_v1.py --config "$1" --jobs "${5:-fedavg}" --results-root results_v2 --runs-subdir "$2" --tag "$3" --seed "$4"
}
run configs/v2_sc_bn.yaml       runs_sc_bn       _sc_bn       0
run configs/v2_aug.yaml         runs_aug         _aug         0
run configs/v2_control.yaml     runs_control     _control     1
run configs/v2_sc_bn.yaml       runs_sc_bn       _sc_bn       1
run configs/v2_aug.yaml         runs_aug         _aug         1
run configs/v2_noise_t10.yaml   runs_noise_t10   _noise_t10   0
run configs/v2_noise_t11.yaml   runs_noise_t11   _noise_t11   0
echo "study 2 chain finished"
