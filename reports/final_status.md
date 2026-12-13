# Final status

Scope: CPU demo scale (128 px, ~2,500 images per source, 8 epochs/rounds). Split seed 0 for everything unless stated. Full details and numbers: `reports/final_research_report.md`.

## 1. What was implemented
| Item | Where |
|---|---|
| Dataset validation (19 PASS / 6 WARN / 0 FAIL) | `scripts/validate_dataset.py`, `reports/02_dataset_validation.md` |
| Bug fix (artifact correlation), matched checkpoint selection (mean per-site val AUC), run metadata/budget/communication logging, overwrite protection, richer metrics (precision, confusion matrix, threshold, bootstrap CI) | `sfx/...`, `reports/03_stage3a.md` |
| Local, central, FedAvg, FedPer, FedBN runs with automatic result tables | `scripts/run_baselines_v1.py`, `scripts/compare_results.py` |
| Heatmap diagnostics (alignment, content-free inputs, target, layer, baseline, lesion mass vs centre baseline) | `scripts/diagnose_heatmaps.py`, `reports/05_heatmap_findings.md` |
| Controlled paired artifact experiment (clean / planted / reversed / moved ruler) | `scripts/artifact_experiment.py`, `reports/06_artifact_experiment.md`, `reports/07_federated_artifact.md` |
| FedAvg / FedPer / FedBN with S6 as an extra client | `configs/v1_cpu_s6client.yaml` |
| **Selective explanation consistency** (prediction term; whole-map explanation term; localised explanation term), differentiable CAM, paired leak-free data | `sfx/train/consistency.py`, `sfx/data/paired.py`, `sfx/models/resnet.py` (`forward_cam`), `sfx/train/trainer.py`, `sfx/fl/engine.py`, configs `v1_cpu_s6client_sc*.yaml` |
| Baseline-vs-SC evaluation with guards against degenerate maps | `scripts/evaluate_consistency.py` |
| Six figures | `scripts/make_figures.py`, `reports/figures/fig1..fig6` |
| Reports | `reports/final_research_report.md`, `reports/demo_guide.md`, this file |

## 2. Experiments that completed (all seed 0 unless stated)
| Experiment | Output |
|---|---|
| Central, FedAvg, local (S1-S6), FedPer, FedBN (3 clients) | `results_v1/runs/` , `results_v1/tables/` |
| FedAvg, FedPer, FedBN with S6 client | `results_v1/runs_s6client/`, `results_v1/tables_s6client/` |
| Artifact experiments (original and S6-client models) | `results_v1/artifact_experiment/`, `results_v1/artifact_experiment_s6client/` |
| FedAvg+S6 with SC: whole-map term / prediction-only / localised term | `results_v1/runs_s6client_sc/`, `..._sc_predonly/`, `..._sc_region/` |
| Baseline-vs-SC evaluation | `results_v1/consistency_eval/seed0/` (`results.json`, `results.md`, `summary_table.csv`, `A_*.csv`) |
| Second training seed (split seed 1): baseline, localised SC, prediction-only SC completed: `results_v1/runs_s6client/fedavg_seed1`, `results_v1/runs_s6client_sc_region/fedavg_seed1`, `results_v1/runs_s6client_sc_predonly/fedavg_seed1`; evaluation `results_v1/consistency_eval/seed1/` (whole-map variant and FedBN/FedPer were not repeated) |
| Baseline-era heatmap diagnostics (224 px models) | `reports/heatmap_diagnostics/` |

## 3. Tests
`python -m pytest -q`: **60 passed** (earlier modules 52 incl. 7 for Stage 3a; 8 new for selective consistency: differentiable CAM equals reported Grad-CAM, loss terms zero/positive/stop-gradient, paired data leak-free and label-preserving with correct variant masks, the term changes training (whole-map and localised modes), the loss is optimisable, region-term behaviour). Smoke tests on real data (`scripts/smoke_test.py`, an SC smoke run) passed before each long run. Saved checkpoints were re-loaded and evaluated by the evaluation scripts. Output: `results_v1/full_tests_final.txt`.
Note: two test-suite problems early on were environmental (C: drive full); the suite must be run with `--basetemp` on D: if C: is low.

## 4. Not done / incomplete
- **Ditto** (never run; command in `reports/demo_guide.md`).
- Selective consistency for **FedBN/FedPer** (planned, cancelled when the explanation term collapsed), hence **preservation of between-site differences is untested** for the SC models.
- Forced cross-site consistency baseline; explanation-divergence decomposition; S4/S5 population-shift explanation experiments; faithfulness (deletion/insertion) tests; lesion-localization training; other artifact types.
- Full-resolution (224 px) / full-data versions of the new experiments.
- Tuning lambda on validation data (one untuned setting used).

## 5. Claims the evidence supports (simulation, demo scale)
- With S6 in training, FedAvg, FedPer and FedBN all respond to the ruler (change in P(malignant) about +0.15 to +0.18 against -0.03 for FedAvg without S6, paired CIs exclude zero); FedPer/FedBN clients without a ruler in their data respond as strongly (one seed).
- A prediction-level invariance penalty on same-image pairs reduces the ruler-induced shift in P(malignant) and prediction flips in **both split seeds** (seed 0: -0.025 to -0.049; seed 1: -0.058 and -0.078; paired CIs exclude zero), keeping clean S6/S1 AUC (seed 0: 0.860-0.881 vs 0.873; seed 1: 0.883-0.885 vs 0.874); it does not reach the no-S6 control. The exact size is uncertain: the baseline's own ruler effect differs by 0.058 between seeds (0.172 vs 0.230).
- A **cost that replicated**: S2 own-site AUC fell under SC in both seeds (prediction-only: 0.792 -> 0.738 and 0.681 -> 0.612). Cause not investigated.
- Explanation-level penalties in two forms made the maps collapse to image-independent patterns (whole-map: seed 0 only; localised: both seeds); apparent stability gains are an artifact of that.
- IG with a black baseline cannot test ruler reliance; random networks reach lesion-mass scores comparable to trained Grad-CAM (centre bias).

## 6. Claims that must NOT be made
- That selective consistency improves explanation quality, faithfulness or lesion localization, or "removes" artifact reliance.
- That it preserves legitimate site differences (not tested for the final variants).
- That results generalize beyond a ruler artifact, one simulated site, two training/split seeds (one for most experiments), 128 px, ~2,500 images per source.
- That selective consistency "does not hurt performance": S1/S6 clean AUC was kept, but S2 AUC dropped in both seeds.
- That S1-S3 are real hospitals or verified institutions; that S4-S6 are anything but simulated.
- Any ranking of FedAvg/FedPer/FedBN/central/local (one seed, overlapping intervals).
- Clinical validity of any explanation map; that heatmap agreement or stability proves correctness.
- Statistical significance beyond the stated paired bootstrap intervals (which ignore lesion clustering and training-seed variance).

## 7. Disk / environment notes
C: was repeatedly nearly full (0-11 GB free); ~2 GB of my own pytest temp folders on C: were deleted early on. New outputs are on D: (`results_v1/` about 1 GB plus caches). The job chains stop before a new job if C: < 0.4 GB or D: < 20 GB.

## Addendum: study 2, study 3 (personalized FL), and live demo
- **Study 2** (`reports/study2_report.md`): decorrelating augmentation (AUG) removes 72% (seed 0) / 91% (seed 1) of the baseline's excess ruler effect (recomputed from saved `results_v2/eval/seed*/results.json`); clean AUC retained. The earlier "S2 cost" is within training-seed noise (S2 AUC range 0.050 across baseline retrains).
- **Study 3 (Personalized FL + AUG)** (`results_v3/eval/perfl_results.json`, `results_v3/eval/perfl_summary.csv`): FedPer vs FedBN selection on validation AUC was **inconclusive** (mean gap 0.028 < 0.03 across runs), so both were carried forward across split seeds 0 and 1. Adding AUG on S6 reduced the S6 ruler effect from `0.164 -> 0.016` (seed 0) and `0.218 -> 0.021` (seed 1) for FedPer, and `0.178 -> 0.002` (seed 0) and `0.262 -> 0.069` (seed 1) for FedBN (all paired 95% CIs exclude zero), while keeping clean S1-S3 AUC within 0.03 of baseline (FedBN S2 thresholded sensitivity/ECE remain poor at threshold 0.5 in both baseline and +AUG).
- **Not proven:** preservation of clinically meaningful site differences. Only descriptive per-site/prevalence/between-site checks were done, low powered, with simulated shifts and two seeds.
- **Live demo:** `demo/app.py` (`.venv\Scripts\python.exe demo\app.py`, then http://127.0.0.1:8765).
