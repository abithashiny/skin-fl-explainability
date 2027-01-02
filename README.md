# sfx: Explainability & Artifact Reliance in Federated Skin-Lesion Classification

A reproducible PyTorch research pipeline and interactive dashboard studying **federated skin-lesion classification** (benign vs. malignant on ISIC 2019), **shortcut/artifact transfer across clients**, **selective explanation consistency**, and **artifact-decorrelating augmentation (AUG)** across global (`FedAvg`) and personalized (`FedPer`, `FedBN`) federated learning.

> **Research prototype — not a medical device.**
> No clinical validity is claimed. Sites `S1`–`S3` are dataset-derived source partitions of ISIC 2019 (inferred from `lesion_id` prefix and image dimensions), not verified hospitals; `S4`–`S6` are **simulated** conditions; the ruler is a **synthetic** artifact.

---

## 1. Project Architecture & Repository Map

| Path | Purpose |
|---|---|
| `sfx/` | Core package: ISIC 2019/2018 data & site splits (`sfx/data/`), ResNet-18 model (`sfx/models/`), training, selective consistency & evaluation (`sfx/train/`), FL simulation (`sfx/fl/`), metrics (`sfx/metrics/`), Grad-CAM & Integrated Gradients (`sfx/xai/`), config/logging utilities (`sfx/utils/`) |
| `scripts/` | CLI entrypoints for Modules 1–10 (`run_module.py`), dataset audit (`validate_dataset.py`), baseline & FL chains (`run_baselines_v1.py`, `run_seed1_sc.sh`, `run_study2.sh`, `run_perfl.sh`), evaluations (`artifact_experiment.py`, `evaluate_consistency.py`, `evaluate_simulation.py`, `evaluate_perfl.py`, `diagnose_heatmaps.py`), tables & figures (`compare_results.py`, `make_figures.py`), setup & smoke checks (`check_setup.py`, `smoke_test.py`) |
| `configs/` | YAML configurations: full-scale baseline (`default.yaml`), CPU demo-scale (`v1_cpu*.yaml`, `v2_*.yaml`, `v3_perfl_*.yaml`) |
| `demo/` | Interactive 7-tab web dashboard (`demo/app.py` + `demo/index.html`) |
| `reports/` | Audit, validation, heatmap diagnostics, Study 1 & Study 2 reports (`final_research_report.md`, `study2_report.md`), `final_status.md`, `demo_guide.md`, generated figures (`reports/figures/fig1..fig6.png`), and `presentation/Project_Review_Presentation.pptx` |
| `results_v3/` | Tracked Study 3 personalized-FL evaluation outputs (`eval/perfl_results.json`, `eval/perfl_summary.csv`, `runs_perfl_{aug,base}/`) |
| `tests/` | `pytest` suite covering data modules, FL methods, Grad-CAM/IG, Stage 3a logging/selection, selective consistency, Study 2 BN-safe/AUG/train-seed, and the demo Grad-CAM pipeline |

### Pipeline Modules (0–10)

| Module | What it does | Main output |
|---|---|---|
| 0 | Project skeleton, YAML config, seeding, logging | `configs/default.yaml` |
| 1 | Reads ISIC 2019, infers source partition (`S1` HAM, `S2` BCN, `S3` MSK), binary label (`ak_policy: exclude`), audit | `results*/module1/dataset_audit.csv` |
| 2 | Attaches ISIC 2018 Task 1 expert lesion masks (where available) and bounding boxes | `results*/module2/overlay_*.png`, `mask_coverage.csv` |
| 3 | Center-crops & resizes images/masks/boxes, caches arrays, flags exact duplicates | `cache*/`, `results*/module3/overlay_cached.png` |
| 4 | Builds sites `S1`–`S6` (`S4`/`S5` shifted splits carved from `S2`; `S6` copy of `S1`) and lesion-grouped train/val/test splits | `results*/module4/site_summary.csv` |
| 5 | Plants deterministic label-correlated synthetic artifact (`ruler` / `ink_marker` / `vignette` / `color_cast`) in `S6` | `results*/module5/artifact_examples.png` |
| 6 | ResNet-18 local-only (per site) and centralized (pooled) training | `results*/runs/local_seed*/`, `central_seed*/` |
| 7 | Centralized model with a learned site embedding | `results*/runs/site_conditioned_seed*/` |
| 8 | `FedAvg` | `results*/runs/fedavg_seed*/` |
| 9 | `FedPer`, `FedBN`, `Ditto` | `results*/runs/{fedper,fedbn,ditto}_seed*/` |
| 10 | Fixed stratified probe set, Grad-CAM & Integrated Gradients, randomization sanity check | `results*/module10/<setup>_seed*/overlay_gradcam.png` |

---

## 2. Summary of Completed Studies & Findings

All three experimental studies were conducted at CPU demo scale (`128x128` px, ~2,500 images per source, 8 epochs/rounds, validation-only checkpoint selection by mean per-site validation ROC-AUC):

1. **Study 1 — Artifact Transfer & Selective Explanation Consistency** ([final_research_report.md](reports/final_research_report.md))
   - **Shortcut transfer:** Adding simulated site `S6` (copy of `S1` with label-correlated ruler, `P(ruler|malignant)=0.8`, `P(ruler|benign)=0.2`) causes `FedAvg`, `FedPer`, and `FedBN` to rely on the ruler (`dP(malignant)` ~ `+0.15` to `+0.18` on artifact-bearing `S6` test images), including clean clients (`S1`) whose own training data never contained a ruler.
   - **Selective explanation consistency (SC):** Prediction-level invariance (`KL(p(variant) || p(image))`) reduced ruler-induced probability shift and prediction flips in split seeds 0 and 1 while preserving clean `S1`/`S6` AUC, though only partially (`13%`–`43%` closure vs. no-`S6` control).
   - **Negative finding (explanation-level penalties):** Both whole-map TV and localized region-mass explanation terms collapsed Grad-CAM maps toward image-independent patterns (between-image Spearman similarity `0.69`–`0.78` vs. `0.07` baseline), showing why anti-collapse guards are mandatory.
   - **IG baseline finding:** Integrated Gradients with a black baseline tracks frame brightness rather than dark rulers (`reports/05_heatmap_findings.md`).

2. **Study 2 — Decorrelating Augmentation (AUG) vs. BN-Safe SC** ([study2_report.md](reports/study2_report.md))
   - Inserting the synthetic ruler on `S6` training images with equal probability (`0.5`) in both classes (**AUG**) removed `72%` (seed 0) and `91%` (seed 1) of the baseline's excess ruler shift in `FedAvg`, preserved clean AUC (`0.866` / `0.882` vs. `0.873` / `0.874` baseline), and retained image-specific Grad-CAM maps while lowering ruler attribution mass.
   - Training-seed noise-floor retrains showed `S2` AUC spreads of `0.050` across identical baseline configs, explaining earlier per-site fluctuations.

3. **Study 3 — Personalized FL (`FedPer`, `FedBN`, & `Ditto`) + AUG across 8 Seeds (`0–7`)** (`results_v3/eval/perfl_results.json`)
   - Validation-only model selection between `FedPer` and `FedBN` was **inconclusive** (mean gap `-0.003 < 0.03` margin across 8 seeds), so `FedPer`, `FedBN`, and `Ditto` were all evaluated across **8 identical split seeds (`0–7`)**.
   - **Overall Best Model (`Ditto`)**: Across 8 seeds, **Ditto** achieved the highest clean AUC (`0.801 ± 0.011` vs. `FedPer` `0.772`, `FedBN` `0.769`), strongest site-specific adaptation (`own-site advantage +0.134` vs. `+0.004` / `+0.039`), lowest baseline ruler shift (`|dP| = 0.061` vs. `0.191` / `0.135`), and better calibration than `FedBN` (`ECE 0.126` vs. `0.303`).
   - **AUG** consistently reduced the ruler-induced probability shift and class flip rates across all three personalized families (`FedPer`, `FedBN`, `Ditto`) while preserving clean AUC.

4. **Study 4 — ConvNeXt-Tiny Backbone Upgrade (`160×160`, CPU)** (`configs/v4_convnext_cpu.yaml`, `configs/v4_convnext_aug_cpu.yaml`)
   - Upgrading the backbone from `ResNet-18` (`128×128`) to `ConvNeXt-Tiny` (`160×160`, 15–20 rounds on CPU) improved mean test accuracy by **+4% to +6%**:
     - `FedAvg`: **79.83%** mean acc / **84.89%** ROC-AUC (vs. ResNet-18 `74.52%` / `79.63%`)
     - `FedPer`: **80.12%** mean acc / **85.40%** ROC-AUC (vs. ResNet-18 `75.76%` / `79.77%`)
     - `Ditto`: **81.28%** mean acc / **85.40%** ROC-AUC (**81.49%** mean acc with `20r × 2ep + Aug`)
   - Both backbones are integrated into the interactive dashboard (`demo/app.py` + `demo/index.html`), alongside FL/PL-specific metrics (**Worst-Client AUC**, **Cross-Client Std**, **Gain vs. FedAvg/Local**, **Convergence Speed**, **Brier Score**, **Sensitivity @ 90% Specificity**, **Counterfactual Flip Rate**, and **Randomization Gate ρ**).

5. **Study 5 — ConvNeXt-Tiny Full-Dataset GPU (`224×224`, RTX 4060)** (`configs/v5_convnext_gpu.yaml`)
   - Training on the full ISIC 2019 dataset (`6,941` S1 / `4,885` S2 / `2,029` S3) at native `224×224` resolution for `15` rounds on an NVIDIA RTX 4060 Laptop GPU achieved:
     - `FedAvg`: **81.71%** mean acc / **88.43%** ROC-AUC (`S1: 88.50%`, `S2: 76.95%`, `S3: 79.68%`)
     - `FedPer`: **81.56%** mean acc / **87.47%** ROC-AUC (`S1: 89.85%`, `S2: 73.77%`, `S3: 81.05%`)
     - `Ditto`: **81.58%** mean acc / **87.90%** ROC-AUC (`S1: 90.18%`, `S2: 74.64%`, `S3: 79.91%`, peak val AUC **90.53%**)

6. **Q1 Journal Revision — Stages 1–3 Completed** (`scripts/run_q1_stage{1,2,3}.py`, `scripts/analyze_q1_stage{1,2}.py`)
   - **Stage 1 (Matched Control & Reversed-Association, 200 runs, 10 paired seeds):**
     - All 4 methods (`FedAvg`, `FedPer`, `FedBN`, `Ditto`) show highly significant artifact transfer vs. the matched ruler-free `S6` control (**exact sign-flip `p = 0.0020`** on every method), cleanly flip sign under reversed association (`p1=0.2, p0=0.8`), and achieve **`72.4%–96.6%` closure** under AUG (`results_q1_stage1/summary_table.csv`).
   - **Stage 2 (Dose–Response Sweeps, 54 runs):**
     - Strong monotonic dose–response (`ΔP ~ client_weight × Δ`): **slope `+1.4492` (95% CI `[+0.8855, +2.2088]`), Spearman `ρ = +0.9259` (`p = 3.19e-17`)** across association strength, ruler thickness/contrast/edge, client aggregation weight, multi-client (`S6+S3`), and lesion-disjoint `S1a`/`S1b` splits (`results_q1_stage2/summary.json`).
   - **Stage 3 (Stronger `224×224` AMP + Cosine LR Setup, 15 runs):**
     - Clean-only validation selection across **EfficientNet-B0** (BatchNorm + `FedBN`) and **ConvNeXt-Tiny** (LayerNorm + `FedLN`) achieves **`0.9070` clean val AUC** and **`84.20%` mean test accuracy** (`ConvNeXt-Tiny FedAvg matched`), with AUG closing ruler shift across both normalization families (`results_q1_stage3/stage3_summary.csv`).

For explicit scope limits and unsupported claims, see [final_status.md](reports/final_status.md).

---

## 3. Environment Setup & Verification

1. **Create and activate a virtual environment** (Python 3.10+):
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - macOS / Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
2. **Install dependencies and PyTorch**:
   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   # CPU-only PyTorch (or install the CUDA build from https://pytorch.org/get-started/locally/):
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   ```
3. **Verify environment & run the unit test suite**:
   ```bash
   python scripts/check_setup.py
   python -m pytest -q
   ```
   *(On Windows if `C:` is low on disk space, pass `--basetemp=.pytest_tmp` so pytest keeps temporary files on the project drive.)*
   Tests use tiny on-the-fly fixtures; any tests requiring pre-trained `.pt` checkpoints or `ISIC2019/` skip cleanly when those gitignored files are absent.

---

## 4. Running the Interactive Web Demo

Start the local server (no external web frameworks required):
```bash
python demo/app.py
```
Then open **http://127.0.0.1:8765** in your browser (or pass a port, e.g. `python demo/app.py 8800`).

- **Works immediately from a clean git clone:**
  - **Personalized FL: Baseline vs Improved PerFL** (Tab 5), **3-Model Analysis** (Tab 6), and **Federated vs Personalized FL** (Tab 7) load directly from the tracked `results_v3/eval/perfl_results.json` (8 seeds `0–7`).
  - **Federated Architecture** (Tab 4) renders the simulation diagram (including `Ditto`).
- **Requires local checkpoints / dataset (gitignored):**
  - **Image Demo** (Tab 1) runs live inference + Grad-CAM on uploaded or `ISIC2019/` sample images when trained `.pt` checkpoints exist under `results_v1/`, `results_v2/`, and `results_v3/`.
  - **Model Evaluation** (Tab 2) and **Method Comparison** (Tab 3) load saved Study 1/2 outputs from `results_v1/` and `results_v2/`.

See [demo_guide.md](reports/demo_guide.md) for a walkthrough.

---

## 5. Reproducing the Full Pipeline & Studies (Optional — Requires ISIC Data)

1. **Download the datasets** (free, non-commercial research licenses):
   - ISIC 2019 training images, ground-truth CSV, and metadata CSV: https://challenge.isic-archive.com/data/
   - ISIC 2018 Task 1 training ground-truth masks: same page
2. **Point a config at your local data** (e.g., `configs/default.yaml` or `configs/v1_cpu.yaml` under `data.isic2019`). Use `python scripts/inspect_dataset.py <path>` if unsure of folder layout.
3. **Run modules & studies**:
   ```bash
   # Dataset validation audit (read-only)
   python scripts/validate_dataset.py

   # Build 128px CPU demo-scale data (Modules 1-5)
   python scripts/run_module.py --config configs/v1_cpu.yaml --module data

   # 5-minute end-to-end smoke test
   python scripts/smoke_test.py

   # Study 1: baselines, S6 client, selective consistency, evaluation, tables, figures
   python scripts/run_baselines_v1.py --seed 0
   python scripts/run_baselines_v1.py --config configs/v1_cpu_s6client.yaml --jobs fedavg,fedper,fedbn --runs-subdir runs_s6client --tag _s6client --seed 0
   python scripts/evaluate_consistency.py --seed 0 --out results_v1/consistency_eval/seed0
   python scripts/compare_results.py --out results_v1/tables
   python scripts/make_figures.py --seed 0

   # Study 2 & Study 3 chains (Git Bash / WSL)
   bash scripts/run_study2.sh
   python scripts/evaluate_simulation.py --seed 0 --out results_v2/eval/seed0
   python scripts/evaluate_simulation.py --seed 1 --out results_v2/eval/seed1

   bash scripts/run_perfl.sh
   python scripts/evaluate_perfl.py --seeds 0,1 --out results_v3/eval
   ```
Existing runs are never overwritten unless `--allow-overwrite` is passed.
