# Stage 3a: bug fixes, run logging, matched checkpoint selection, richer metrics

Baseline outputs (`results/`, `cache/`, `configs/default.yaml`) were NOT modified. New work lives in `results_v1/`, `cache_v1_128/`, `configs/v1_cpu.yaml`, `reports/`.

## Changes
| Item | File | What changed |
|---|---|---|
| Artifact correlation bug | `sfx/data/artifacts.py` | `measure_correlation` now materialises its input (a `zip` was consumed twice -> `P(artifact|benign)=NaN`). Verified on real data: S6 P(art|malignant)=0.805, P(art|benign)=0.203 (full data); 0.804/0.194 (v1 demo data) |
| Matched checkpoint selection | `sfx/train/trainer.py`, `setups.py` | Central/local now select the epoch by **mean over sites of validation ROC-AUC** (per-site validation loaders), the same rule FedAvg/FedPer/FedBN/Ditto already used. Test data never used. Per-site val AUCs are logged in `history.csv` |
| Budget accounting | `trainer.py`, `engine.py` | samples processed, optimizer steps, rounds/epochs, aggregation weights, shared-parameter bytes, communication bytes (up+down) |
| Run metadata | `sfx/utils/runlog.py` | each run writes `run_meta.json` (config snapshot, seed, device, wall time, torch/python versions, selection rule, budget) |
| Overwrite protection | `runlog.py`, `setups.py`, `engine.py`, `run_module.py` | existing runs are never silently replaced (`RunExists`); `--allow-overwrite` / `project.allow_overwrite` to opt in |
| Separate output roots | `sfx/utils/config.py` | `project.runs_dir`, `project.explain_dir` |
| Richer metrics | `sfx/metrics/prediction.py` | precision, confusion counts (tp/tn/fp/fn), threshold recorded; `bootstrap_ci` (approximate: ignores lesion clustering); `mean_site_score` |
| Result tables | `scripts/compare_results.py` | generates CSV/Markdown tables from saved metrics (mean +- std over seeds, budgets). Run on the old baseline it reproduces the recorded AUCs (central S1 0.937, FedAvg S1 0.932, ...) |
| Validation | `scripts/validate_dataset.py` | see `02_dataset_validation.md` |
| Tests | `tests/test_stage3a.py` | 7 new tests. Full suite: 52 passed |

## CPU-friendly strategy (configs/v1_cpu.yaml)
Demo scale, same pipeline: ~2500 images per source (whole lesions kept), 128 px, 3 split seeds, 8 epochs/rounds, S4/S5 `fraction_of_source` 0.20 (so they are not tiny).
Resulting v1 sites (seed 0, train/val/test): S1 1716/385/399, S2 1135/212/205, S3 1751/374/374, S4 321/70/73, S5 320/88/76, S6 = S1.
Caveats: S2 shrinks to 1552 images after S4/S5 are carved out, S4/S5 test sets are only 73-76 images (wide confidence intervals); masks: 681 images, S3 only.
Measured speed: about 40-65 training images/s (compute-bound; data loading is 1.6 ms/image).
Estimated cost per seed (not measured end to end): central ~15 min, FedAvg ~20 min, 6 local models ~25 min, FedPer/FedBN ~20 min each, Ditto ~40 min.

## Environment issue found
Drive C: had 0 GB free, which made `torch.save` fail inside pytest (temp files). I deleted only the three pytest temp folders created by my own test runs (~2 GB). Run tests with the temp dir on D: (`--basetemp`), see README section below.
