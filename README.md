# sfx: explanation divergence in federated skin-lesion classification (Modules 0-10)

Skin lesion image -> benign / malignant prediction, trained across three "hospitals" (federated learning),
with a Grad-CAM / Integrated-Gradients heatmap for every site's model.
Real data only (ISIC 2019). No synthetic data is used anywhere in the pipeline.

| Module | What it does | Main output |
|---|---|---|
| 0 | Project skeleton, config, seeding, logging | `configs/default.yaml` |
| 1 | Reads ISIC 2019, assigns each image to its source institution (S1 HAM/Vienna, S2 BCN/Barcelona, S3 MSK), binary label, audit | `results/module1/dataset_audit.csv` |
| 2 | Attaches expert lesion masks (ISIC 2018 Task 1) by image id, derives boxes | `results/module2/overlay_*.png`, `mask_coverage.csv` |
| 3 | Resizes to 224x224 RGB, moves masks/boxes with the image, caches arrays, finds exact duplicates | `cache/`, `results/module3/overlay_cached.png` |
| 4 | Sites S1-S6 and lesion-grouped train/val/test splits (5 seeds) | `results/module4/site_summary.csv` |
| 5 | Planted label-correlated artifact (ruler / ink / vignette / colour cast) in S6 | `results/module5/artifact_examples.png` |
| 6 | ResNet-18 local-only (per site) and central (pooled) training | `results/runs/local_seed0/`, `central_seed0/` |
| 7 | Central model with a site embedding | `results/runs/site_conditioned_seed0/` |
| 8 | FedAvg | `results/runs/fedavg_seed0/` |
| 9 | FedPer, FedBN, Ditto | `results/runs/fedper_seed0/` ... |
| 10 | Fixed probe set, Grad-CAM and Integrated Gradients for each site model, sanity check | `results/module10/<setup>_seed0/overlay_gradcam.png` |

NOT in this zip yet: model-derived lesion masks for sites without expert masks, explanation metrics (Module 11),
divergence and decomposition (12), planted-truth scoring (13), consistency methods (14), leakage probe and experiment runner (15), statistics (16).

## 1. What to download and install (once)

1. **Python 3.10, 3.11 or 3.12** from https://www.python.org/downloads/ . On Windows tick "Add python.exe to PATH" in the installer.
2. **VS Code** from https://code.visualstudio.com/ , then inside VS Code install the extensions **Python** and **Pylance** (Extensions icon on the left, search, Install).
3. **(Optional) NVIDIA GPU users:** make sure your graphics driver is up to date. You do not need to install CUDA separately; the PyTorch wheel carries it. No GPU? It still works on CPU, just slower (Module 6-9 trials: use the quick settings in section 5).
4. **The data** (all free; you must accept each licence, non-commercial use):
   - ISIC 2019 training set: images, ground truth CSV and metadata CSV: https://challenge.isic-archive.com/data/
   - ISIC 2018 Task 1 training ground truth (lesion masks): same page
   - (Provenance and terms) HAM10000: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T
   Unzip them anywhere, for example `D:\data\ISIC2019\` (about 10 GB for the images).

## 2. Open the project in VS Code

1. Unzip `skin_fl_explainability.zip`.
2. VS Code: **File > Open Folder...** and choose the `skin_fl_explainability` folder.
3. Open a terminal inside VS Code: **Terminal > New Terminal**. All commands below are typed there.

## 3. Create the environment and install packages

Windows (PowerShell):
```
python -m venv .venv
.venv\Scripts\Activate.ps1
```
(If PowerShell refuses to run the script: `Set-ExecutionPolicy -Scope Process Bypass` and try again.)

macOS / Linux:
```
python3 -m venv .venv
source .venv/bin/activate
```

Then, on every OS:
```
python -m pip install --upgrade pip
pip install -r requirements.txt
```
PyTorch (choose ONE):
- NVIDIA GPU: open https://pytorch.org/get-started/locally/ , pick Stable / your OS / Pip / Python / CUDA, and run the command it shows.
- CPU only: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`

Tell VS Code to use this environment: press **Ctrl+Shift+P**, type **Python: Select Interpreter**, choose the one inside `.venv`.

Check everything: `python scripts/check_setup.py` (all lines should say OK), then `python -m pytest -q` (all tests should pass; it uses tiny dummy files, takes a few minutes on CPU; the first run of the real model needs internet once to fetch ImageNet weights).

## 4. Point the project at your data

Open `configs/default.yaml` and set the four paths under `data.isic2019` (use forward slashes on Windows):
```yaml
images_dir: "D:/data/ISIC2019/ISIC_2019_Training_Input"
ground_truth_csv: "D:/data/ISIC2019/ISIC_2019_Training_GroundTruth.csv"
metadata_csv: "D:/data/ISIC2019/ISIC_2019_Training_Metadata.csv"
masks_dir: "D:/data/ISIC2018/ISIC2018_Task1_Training_GroundTruth"
```
Not sure about folder names? `python scripts/inspect_dataset.py "D:/data/ISIC2019"` prints what is inside.

Decide with your guide: `ak_policy` (actinic keratosis: exclude / benign / malignant) and which classes count as malignant.

## 5. Run it, module by module

First a fast trial on a small subset (recommended): in the config set `max_images_per_site: 300`, `image_size: 128`, `train.epochs: 3`, `fl.rounds: 3`.
Then:
```
python scripts/run_module.py --module 1
python scripts/run_module.py --module 2
python scripts/run_module.py --module 3
python scripts/run_module.py --module 4
python scripts/run_module.py --module 5          # or:  --module data   (runs 1-5)
python scripts/run_module.py --module 6 --setup local --site all
python scripts/run_module.py --module 6 --setup central
python scripts/run_module.py --module 7
python scripts/run_module.py --module 8
python scripts/run_module.py --module 9 --setup fedper
python scripts/run_module.py --module 9 --setup fedbn
python scripts/run_module.py --module 9 --setup ditto
python scripts/run_module.py --module 10 --setup fedbn
```
Other seeds: add `--seed 1` (splits and training change with the seed). Full run: reset the config to the real settings (no `max_images_per_site`, 224, 10 epochs / rounds). Re-running Module 3 is skipped when nothing changed; `--force` rebuilds.

## 6. What to look at after each module (open the files in VS Code)

| After | Open | What you should see |
|---|---|---|
| 1 | `results/module1/dataset_audit.csv`, `provenance_crosstab.csv` | three sources (HAM, BCN, MSK); the crosstab should be almost entirely on the diagonal (prefix rule and size rule agree) |
| 2 | `results/module2/overlay_*.png`, `mask_coverage.csv` | yellow outline on the lesion, red box around it; coverage per source (it will be partial) |
| 3 | `results/module3/overlay_cached.png` | the same lesions after resizing, boxes still on them |
| 4 | `results/module4/site_summary.csv`, `site_distributions.png` | S4 younger and more benign, S5 older and more malignant, S6 = S1 |
| 5 | `results/module5/artifact_examples.png`, `correlation.json` | clean vs marked image; P(artifact given malignant) about 0.8, given benign about 0.2 |
| 6-9 | `results/runs/<setup>_seed0/metrics.json`, `history.csv` | AUC, F1, sensitivity, specificity, ECE per site; `artifact_reliance` shows AUC with the artifact planted / removed / flipped |
| 10 | `results/module10/<setup>_seed0/overlay_gradcam.png`, `summary.json` | one column of heatmaps per site model on the same images; randomization check well below 1 |

## 7. Design notes you should know

- The three sites are the three source institutions inside ISIC 2019 (HAM10000 = Vienna, BCN_20000 = Barcelona, MSK). S1 is described in its paper as one dataset; check its source details before calling it one hospital.
- Source assignment uses the lesion_id prefix first, then the image size; the crosstab shows how well they agree on YOUR download. Override with `provenance_csv` if needed.
- Splits keep all images of one lesion together (lesion_id). MSK images have no lesion_id, so each image is its own group.
- S4 and S5 are carved out of S2 (by age and malignant prior) and removed from it. S6 is an exact copy of S1 with a planted, label-correlated artifact.
- Expert lesion masks exist only for part of the images. Boxes and masks are NaN / empty where none exists; never treated as expert when derived.
- Crop style and resolution differ by source, so a model (and a site-discriminator probe later) can tell the sources apart; this is a real property of the data.
- `resize_mode: center_crop` avoids black bars that would identify the source; 4:3 images lose their left/right edges.
- Federated learning here is simulated in one process: each site is a client; nothing leaves the machine.

## 8. Troubleshooting

| Message | Fix |
|---|---|
| `images_dir not found` | Fix the paths in `configs/default.yaml` |
| `ground truth CSV is missing columns` | Use the official `ISIC_2019_Training_GroundTruth.csv` (columns MEL, NV, BCC, AK, BKL, DF, VASC, SCC) |
| Module 1 warns prefix and size agree on less than 95% | Open `provenance_crosstab.csv`; supply `provenance_csv` |
| `S3 ... no images with provenance` | Your download has no MSK-style images; change `sites.real` |
| `CUDA out of memory` | lower `train.batch_size` / `fl.batch_size` |
| Slow on CPU | use the quick settings in section 5 |
| `No module named sfx` | run commands from the project folder (the one containing `sfx/`) |

## 9. Stage 2/3a additions (validation, CPU demo config, run logging)

```
python scripts/validate_dataset.py                          # dataset audit -> reports/02_dataset_validation.md (read-only)
python scripts/run_module.py --config configs/v1_cpu.yaml --module data      # build the 128px demo-scale data in results_v1/ and cache_v1_128/
python scripts/smoke_test.py                                # ~5 min end-to-end check on real data before long runs
python scripts/run_module.py --config configs/v1_cpu.yaml --module 6 --setup central --seed 0
python scripts/run_module.py --config configs/v1_cpu.yaml --module 6 --setup local --site all --seed 0
python scripts/run_module.py --config configs/v1_cpu.yaml --module 8 --seed 0
python scripts/compare_results.py                           # tables from saved metrics -> results_v1/tables/
python -m pytest -q --basetemp=D:/skin_cancer/skin_fl_explainability/.pytest_tmp/run   # keep test temp files off a full C: drive
```
Existing runs are never overwritten (add `--allow-overwrite` to replace one). Every run folder has `run_meta.json`
(config snapshot, seed, wall time, training budget, communication bytes, selection rule). All methods choose their checkpoint
by the mean over sites of validation ROC-AUC. `configs/default.yaml` and `results/` are the untouched full-size baseline.
