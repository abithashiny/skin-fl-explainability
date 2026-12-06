#!/bin/bash
# STUDY 3 chain: personalized FL + AUG (CPU demo scale), sequential, disk-guarded, resumable. Outputs under results_v3/.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
run() { $PY scripts/run_baselines_v1.py --config "$1" --jobs "$2" --results-root results_v3 --runs-subdir "$3" --tag "$4" --seed "$5"; }
run configs/v3_perfl_aug.yaml  fedper runs_perfl_aug  _aug_fedper_s0  0
run configs/v3_perfl_aug.yaml  fedbn  runs_perfl_aug  _aug_fedbn_s0   0
run configs/v3_perfl_base.yaml fedper runs_perfl_base _base_fedper_s1 1
run configs/v3_perfl_base.yaml fedbn  runs_perfl_base _base_fedbn_s1  1
run configs/v3_perfl_aug.yaml  fedper runs_perfl_aug  _aug_fedper_s1  1
run configs/v3_perfl_aug.yaml  fedbn  runs_perfl_aug  _aug_fedbn_s1   1
echo "perfl chain finished"
