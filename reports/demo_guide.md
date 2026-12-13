# Demonstration guide

## LIVE DEMO (start here)
Main file: `demo/app.py` (dependency-free Python HTTP server; uses the project's torch, matplotlib, Pillow; nothing is trained). From the project root:
```
.venv\Scripts\python.exe demo\app.py
```
Open http://127.0.0.1:8765 (Ctrl+C stops; other port: `demo\app.py 8800`).

**Five pages** (frontend file `demo/index.html`, served by `demo/app.py`; purple research dashboard, tooltips on metrics, loading indicators, toast messages, empty/error states)
1. **Image Demo** - upload or pick a sample, press Analyse. Table of all models (clean vs synthetic-ruler: class, P(malignant), signed change, flip); click a row for that model's explanations: image | raw Grad-CAM (fixed colour scale) | overlay (opacity slider), explained class + confidence, warnings, and "What did the ruler change?" (signed/absolute change, flip, ruler-region attribution mass/area on the ruler vs clean image). Controls: explain Predicted / Benign / Malignant class; map layer: study layer (4x4) or exploratory finer layer (8x8).
2. **Model Evaluation** - saved test metrics for Centralized, FedAvg, FedPer, FedBN (AUC, accuracy, balanced accuracy, sensitivity, specificity, precision, F1, ECE; per-site chart and table; N/A where missing), plus the FedPer/FedBN selection evidence (validation only; inconclusive).
3. **Method Comparison** - six global FedAvg methods, two split seeds: ruler effect + CI chart, reduction vs baseline (AUG 84% / 86%) and closure vs the no-S6 control (72% / 91%) labelled separately, flip rate, clean/planted/reversed AUC, null-map rate, map similarity, ruler mass.
4. **Federated Architecture** - diagram of simulated sites, local training, FedAvg/FedPer/FedBN aggregation, evaluation; implemented vs conceptual items marked; sites are simulated, not hospitals.

5. **Personalized FL: Baseline vs Improved PerFL** - built only from `results_v3/eval/perfl_results.json` (written by `scripts/evaluate_perfl.py`): (1) FedPer vs FedBN selection from validation histories (rule: |mean gap| >= 0.03 and consistent sign, else inconclusive); (2) per-family summary of the ruler-effect reduction and clean-AUC change with pre-set reading rules (verdict text computed from the numbers); (3) per-site table, clean vs ruler, baseline vs +AUG, with paired differences; (4) site-specificity checks (own-site advantage, between-client differences); (5) live Grad-CAM cards for FedPer/FedBN baseline vs +AUG on the last image analysed in Image Demo. The Image Demo also has a "Trained models" selector (with S6 baseline / with S6 + AUG / without S6) so each site's FedPer and FedBN models can be compared clean vs ruler.

**Personalized-FL experiment (study 3) - how it was run**
- Training (CPU, 128 px, seeds = split seeds 0 and 1, about 212 minutes of training in total, outputs ~1.4 GB under `results_v3/`): `bash scripts/run_perfl.sh` (FedPer+AUG and FedBN+AUG for seeds 0 and 1; FedPer/FedBN baselines with the S6 client for seed 1; seed-0 baselines already existed in `results_v1/runs_s6client`). Configs `configs/v3_perfl_base.yaml`, `configs/v3_perfl_aug.yaml`. Evaluation: `.venv\Scripts\python.exe scripts\evaluate_perfl.py --seeds 0,1 --out results_v3/eval`.
- Method: AUG = the S6 client's training images get the synthetic ruler with equal probability in both classes (no label information); validation/test keep the planted association. Checkpoints are chosen by validation only.
- Test images are identical for all models of a split seed; "ruler" on S1-S3 = a ruler on every image of the site; S6 uses its planted association (P(ruler|malignant)=0.8, P(ruler|benign)=0.2).
- Not done: Ditto, consistency losses for personalized FL, other artifacts, more than two seeds, full resolution. FedBN's S2 model predicts almost every image benign at threshold 0.5 (sensitivity ~0.03, ECE ~0.43) in both baseline and +AUG; its AUC is usable but its thresholded metrics are not.

**Suggested 5-minute flow:** Image Demo (sample image, point out clean vs ruler change and the Grad-CAM shift; switch to Benign/Malignant; open the AUG row) -> Method Comparison (AUG bar vs baseline; collapsed explanation variants in red) -> Model Evaluation (inconclusive FedPer/FedBN) -> Architecture.

**Grad-CAM details and limits**
- Predicted-class maps by default; the earlier malignant-only maps were empty for most predicted-benign images. Both class maps are returned, so the page can switch classes. Same procedure for both layers (real gradients, ReLU, per-image min-max scaling, bilinear upsampling); the study layer uses the project's reference `grad_cam` (tests compare the helper with it).
- Maps are coarse because the study layer is 4x4 at 128 px. **A larger input is not used**: on 24 real images, feeding the same checkpoints 160-224 px input changed P(malignant) by 0.055-0.135 on average (max 0.48) and flipped the class on 1-3 images, so it would invalidate the checkpoints' preprocessing and the saved comparisons. The finer 8x8 layer3 view keeps the input at 128 px but is noisier, was never used in a reported result, and is labelled exploratory.
- Warnings: EMPTY (no positive evidence), NEARLY UNIFORM, EDGE-FOCUSED. Grad-CAM is not a lesion segmentation and is not validated as faithful or clinically meaningful. Single-image values are observations; experiment-level statistics are on page 3.
- Tests: `.venv\Scripts\python.exe -m pytest tests\test_demo_gradcam.py -q` (9 tests).

**Checkpoints and results used (all pre-existing)**
- Personalized: `results_v1/runs/fedper_seed0/models/client_S{1,2,3}.pt`, `results_v1/runs/fedbn_seed0/models/client_S{1,2,3}.pt` (3-client runs, seed 0).
- Global: `results_v1/runs_s6client/fedavg_seed0` (baseline), `results_v2/runs_aug/fedavg_seed0` (AUG), `results_v1/runs/fedavg_seed0` (control).
- Saved metrics: `results_v1/runs/{central,fedavg,fedper,fedbn}_seed0/{metrics.json,history.csv,run_meta.json}`, `results_v2/eval/seed{0,1}/results.json`.

**Grad-CAM in the demo (fixed; what changed and why)**
- Cause of the earlier poor explanations: the demo always explained the *malignant* score. Most images are predicted benign, and for those the malignant map has no positive evidence, so after the ReLU it was entirely empty (34% of 198 test explanations were blank; the predicted-class map was never blank). It was not a preprocessing, layer, gradient or alignment bug: preprocessing matches training (centre crop, bilinear 128 px, ImageNet normalisation; EXIF orientation now also applied), and the demo map equals the project's reference Grad-CAM.
- Now: the **predicted class** is explained (class and confidence shown) with the project's `grad_cam` (real gradients at the last layer4 block, model in eval mode, ReLU, per-image min-max scaling, bilinear upsampling). Each result shows image | raw heatmap (fixed jet colour scale) | overlay (opacity capped at 0.45), for the original and the ruler image, plus a collapsible malignant-score map (the diagnostic used in the ruler study).
- Warnings are displayed for EMPTY maps (no positive evidence: not an explanation), NEARLY UNIFORM maps and EDGE-FOCUSED maps. Maps are 4x4 at 128 px, upsampled, so they are coarse; they indicate where the class score is driven, not a lesion segmentation, and are not validated as faithful or clinically meaningful. "Mass in ruler region / area" on a single image is a visual observation; the validated test-set statistics are in tab 3.
- Tests: `.venv\Scripts\python.exe -m pytest tests\test_demo_gradcam.py -q` (9 tests covering target selection, odd image sizes/modes/EXIF, warnings, overlay alignment, ruler determinism, real-checkpoint maps non-empty, layer3/layer4 equivalence, and Study 3 perFL schemas).

**How the personalized baseline is chosen:** by validation only: the highest mean-over-sites validation ROC-AUC over rounds (`history.csv`, the same score each run used for its own checkpoint selection); test data is never used. A winner is declared only if the gap is at least 0.03 (about the training-seed spread of per-site AUC measured in this project). Across the 3-client seed 0 run and the with-S6 seed 0/1 runs (`results_v3/eval/perfl_results.json`), the mean gap is 0.028 (< 0.03) -> **inconclusive**: both FedPer and FedBN are carried forward and shown separately.

**Repository note (tracked vs. gitignored artifacts):**
- Tracked in git: source code (`sfx/`, `scripts/`, `demo/`), configs, tests, reports/figures, and Study 3 evaluation JSON/CSV/run logs (`results_v3/`).
- Gitignored (must be generated locally with the ISIC 2019 dataset): raw images (`ISIC2019/`), preprocessed caches, `.pt` model checkpoints, and `results_v1/` / `results_v2/`. Personalized models have no S4/S5 test results (N/A); the whole-map variant has no seed-1 run (N/A); model size is not stored per run.

**Limits to state:** research prototype, not a medical device; synthetic ruler only (no claim about other artifacts); one training seed for baselines and two split seeds for the ruler study; demo scale (128 px, ~2,500 images/source); S1-S3 are dataset partitions, S4-S6 simulated; preserving site-level metrics does not prove that clinically meaningful site differences are preserved (not shown); the method comparison is for global FedAvg with an S6 client, and AUG needs a known, simulable artifact. Reduction numbers: AUG removes 84% / 86% of the baseline ruler effect (seeds 0/1), equivalently 72% / 91% of the baseline's excess over the no-S6 control ("closure").

## 0. Requirements
- Python 3.10-3.12, packages from `requirements.txt` plus torch/torchvision (CPU build). Check: `python scripts/check_setup.py`
- ISIC 2019 data already in `ISIC2019/` (paths in `configs/default.yaml`). First use of the pretrained ResNet-18 needs internet once (the weights are cached afterwards).
- Free disk space: about 1.5 GB on C: (temp/paging) and a few GB on D:. If C: is nearly full, run tests with the temp folder on D: (see section 5).

## 1. Short demonstration sequence (about 10 minutes, nothing is retrained)
1. Show the data and site design: open `reports/02_dataset_validation.md` (19 checks passed, 6 warnings, 0 failures) and `reports/figures/fig1_workflow.png`.
2. Show the synthetic artifact: open `reports/figures/fig4_ruler_examples.png` (ruler removed / planted / moved / reversed; yellow = ruler pixels).
3. Show centralized vs federated performance: `reports/figures/fig2_central_vs_federated.png` and `results_v1/tables/results.md`.
4. Show that federation transfers the shortcut: `reports/figures/fig3_prediction_change.png` and `reports/07_federated_artifact.md`.
5. Show the selective-consistency result, including the failed variant: `reports/figures/fig6_baseline_vs_sc.png`, `reports/final_research_report.md` (section "Selective-consistency results").
6. Show explanation maps: `reports/figures/fig5_gradcam_ig_examples.png` (Grad-CAM and Integrated Gradients, baseline vs SC) and `reports/05_heatmap_findings.md` (why IG with a black baseline cannot test artifact reliance).
7. Close with `reports/final_status.md` (what is supported / not supported).

## 2. Regenerate tables and figures from saved results (about 3 minutes)
```
python scripts/compare_results.py --out results_v1/tables
python scripts/compare_results.py --runs-dir results_v1/runs_s6client --out results_v1/tables_s6client
python scripts/evaluate_consistency.py --seed 0 --out results_v1/consistency_eval/seed0
python scripts/make_figures.py --seed 0
```
Outputs: `results_v1/tables*/`, `results_v1/consistency_eval/seed0/{results.json,summary_table.csv,results.md}`, `reports/figures/*.png`.
Open any picture with `start reports\figures\fig6_baseline_vs_sc.png` (PowerShell).

## 3. Reproduce the experiments (CPU demo scale, 128 px, about 20-40 minutes per training run)
```
python scripts/validate_dataset.py                                         # dataset audit (read-only)
python scripts/run_module.py --config configs/v1_cpu.yaml --module data    # build the 128 px demo data (already built)
python scripts/smoke_test.py                                               # 5-minute end-to-end check on real data
python scripts/run_baselines_v1.py --seed 0                                # central, FedAvg, local, FedPer, FedBN, Ditto (disk-guarded chain)
python scripts/run_baselines_v1.py --config configs/v1_cpu_s6client.yaml --jobs fedavg,fedper,fedbn --runs-subdir runs_s6client --tag _s6client --seed 0
python scripts/artifact_experiment.py --config configs/v1_cpu.yaml --runs results_v1/runs --out results_v1/artifact_experiment
# selective consistency (FedAvg with S6 as a client)
python scripts/run_baselines_v1.py --config configs/v1_cpu_s6client_sc.yaml           --jobs fedavg --runs-subdir runs_s6client_sc           --tag _sc           --seed 0   # whole-map term (collapsed)
python scripts/run_baselines_v1.py --config configs/v1_cpu_s6client_sc_predonly.yaml  --jobs fedavg --runs-subdir runs_s6client_sc_predonly  --tag _sc_predonly  --seed 0   # prediction term only
python scripts/run_baselines_v1.py --config configs/v1_cpu_s6client_sc_region.yaml    --jobs fedavg --runs-subdir runs_s6client_sc_region    --tag _sc_region    --seed 0   # localised term
# second split seed (baseline, localised SC, prediction-only SC; about 90 minutes), then its evaluation
bash scripts/run_seed1_sc.sh
python scripts/evaluate_consistency.py --seed 1 --out results_v1/consistency_eval/seed1
# Ditto was NOT run; to add it (about 40 minutes):
python scripts/run_baselines_v1.py --config configs/v1_cpu.yaml --jobs ditto --runs-subdir runs --tag _ditto --seed 0
```
A run that already exists is never overwritten (`RunExists`); choose another seed / `runs_dir`, or pass `--allow-overwrite` to `run_module.py`.
The chain stops before the next job if C: has < 0.4 GB or D: < 20 GB free.

## 4. Heatmap diagnostics
```
python scripts/diagnose_heatmaps.py          # baseline (224 px) models; writes reports/heatmap_diagnostics/
```

## 5. Tests
```
python -m pytest -q --basetemp=.pytest_tmp
```
(52 earlier tests plus the consistency tests; the first full run takes about 5 minutes on CPU. `--basetemp` keeps the large temporary files off a full C: drive.)

## 6. Expected outputs
| Item | Location |
|---|---|
| Trained runs, metrics, `run_meta.json` (config snapshot, budget, time) | `results_v1/runs*/<setup>_seedN/` |
| Baseline-vs-SC evaluation | `results_v1/consistency_eval/seed0/` |
| Artifact experiments | `results_v1/artifact_experiment*/` |
| Figures | `reports/figures/` |
| Reports | `reports/*.md` |

## 7. Troubleshooting
| Symptom | Fix |
|---|---|
| `RuntimeError ... inline_container ... unexpected pos` or `No space left on device` | C: is full. Free space on C:; run tests with `--basetemp` on D:; the chain's guard stops by itself |
| `RunExists: ... already exists` | By design. Use a new `runs_dir`/seed or `--allow-overwrite` |
| `No module named sfx` | run from the project folder |
| A script cannot find a model | the run has not finished: check `results_v1/logs/chain_status*.json` |
| Very slow training | CPU only: training runs at roughly 40-65 images/s; use `--jobs` to run one method at a time |
