#!/bin/bash
# STUDY 3 chain: personalized FL + AUG (CPU demo scale), sequential, disk-guarded, resumable. Outputs under results_v3/.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/Scripts/python.exe
run() { $PY scripts/run_baselines_v1.py --config "$1" --jobs "$2" --results-root results_v3 --runs-subdir "$3" --tag "$4" --seed "$5"; }
for sd in 0 1 2 3 4 5 6 7 8 9; do
  if [ "$sd" -ne 0 ]; then
    run configs/v3_perfl_base.yaml fedper runs_perfl_base "_base_fedper_s${sd}" "$sd"
    run configs/v3_perfl_base.yaml fedbn  runs_perfl_base "_base_fedbn_s${sd}"  "$sd"
  fi
  run configs/v3_perfl_aug.yaml  fedper runs_perfl_aug  "_aug_fedper_s${sd}"  "$sd"
  run configs/v3_perfl_aug.yaml  fedbn  runs_perfl_aug  "_aug_fedbn_s${sd}"   "$sd"
done
echo "perfl chain finished"
