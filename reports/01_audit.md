# Stage 1 audit (read-only) - sfx project

Date: 2026-10-26. No existing file, checkpoint or result was modified. This file is the only addition.
Everything below was measured from the code and the saved outputs; "unverified" means exactly that.

## A. Working components (code reviewed; unit tests exist, not re-run in this audit)
| Area | Status |
|---|---|
| ISIC 2019 loading, binary mapping (MEL/BCC/SCC=1, NV/BKL/DF/VASC=0, AK excluded) | Works. 24,464 of 25,331 rows kept (867 AK excluded), 0 missing image files |
| Source inference (lesion_id prefix, image-size rule) | Prefix and size agree on 100% of HAM/BCN images. MSK = "everything else" (default_other), so it is a residual group, not a verified source |
| Cache, duplicates | 24,464 images at 224x224 center-crop; 42 exact duplicates dropped, 0 across sources |
| Lesion-grouped splits, 5 seeds, validation asserts | Works |
| ResNet-18, local/central/site-conditioned training | Code works |
| FedAvg, FedPer, FedBN, Ditto code | Implemented in `sfx/fl`. Only FedAvg has been run on real data. FedPer/FedBN/Ditto pass unit tests on dummy data only |
| Grad-CAM, IG, randomization check, fixed probe set | Implemented; run for central and FedAvg only |

## B. Bugs and defects found
1. **`measure_correlation` consumes a `zip` twice** (`sfx/data/artifacts.py:149`). `results/module5/correlation.json` shows `n_benign: 0`, `P(artifact|benign)=NaN`. The artifact assignment itself is unaffected; the verification report is wrong.
2. **Local-only results are not valid.** `results/runs/local_seed0/history_local_S*.csv` each contain 1 epoch (metrics.json dated before the FedAvg/central runs). Local AUC about 0.6 vs 0.93 for S1 central. Do not use.
3. **Checkpoint-selection criteria differ.** Central selects on AUC over the *pooled* validation set (best epoch 9). FedAvg selects on the *mean of per-client* validation AUC (best round 5). The brief requires mean per-site AUC for both.
4. **Training budgets are not matched.** Central: 10 epochs over pooled data. FedAvg: 10 rounds x 1 local epoch x 3 clients. Budgets are not recorded in the outputs.
5. **Mask loader silently resizes masks** (`load_mask` in `sfx/data/masks.py`) when sizes differ. In this download it never triggered (see C), but it would hide a mismatch.
6. `run_local` appends into an existing `metrics.json`, so stale sites can persist. Optimizer is re-created every FL round (momentum reset). Augmentation uses global `random` (not worker-safe if `num_workers>0`).
7. No threshold, precision, confusion matrix or paired statistics in `compute_metrics`; no seeds beyond 0 trained; no run metadata (timing, budget, config snapshot) saved.

## C. Unverified assumptions, now partly checked
**Masks (ISIC 2018 Task 1 vs ISIC 2019)** - 772 matched, all in S3/MSK, none in S1/S2/S4/S5/S6.
- Matching is by identical image id; all 772 masks have exactly the same width/height as the ISIC 2019 image (0 mismatches). That is supporting evidence, not proof of correspondence. Not yet done: visual spot check of overlays and a mask-position sanity test.
- Class composition of the masked images: 608 NV, 164 MEL (79% benign, 0 BCC/SCC/BKL...). A localization loss trained on these is **confounded with label and source**.
- Seed-0 split: S3 train 525, val 111, test 136. In the 96-image probe set only **2** images have masks. Localization results from the current probe set would be meaningless; it must be extended from the 136 test masks.

**Probe set** - Valid: 96 images, 8 per site per class for all six sites, all from the seed-0 test split, identical for central and FedAvg. No leakage. Note S6 images are the S1 images with the artifact, so S1 and S6 probe images are not independent.

**Heatmaps near borders** (fraction of attribution on image corners/borders in the saved maps; a uniform map would put ~51% of its argmax in the outer 15% frame):
| Model | method | mean corner density | mean centre density | images with corner>centre | argmax in outer 15% |
|---|---|---|---|---|---|
| central | Grad-CAM | 0.075 | 0.254 | 27% | 38% |
| central | IG | 0.120 | 0.262 | 16% | 65% |
| FedAvg | Grad-CAM | 0.238 | 0.189 | 61% | 56% |
| FedAvg | IG | 0.139 | 0.261 | 11% | 82% |
Interpretation (not a conclusion): the FedAvg Grad-CAM is border-heavy, IG argmax is border-heavy for both. Causes (layer choice, 7x7 resolution bilinear upsampling, padding artifacts in ResNet, per-image min-max normalization, real shortcut use) are not yet separated. Per the brief, nothing is "fixed" until tested.

**Artifact study** - Existing central and FedAvg models never trained on S6, so AUC planted/removed/flipped barely changes (central 0.912/0.937/0.930). That result says nothing about artifact reliance. The only model that trained on S6 is the invalid 1-epoch local model.

**S4/S5** - Carved from S2 by age range and target group-level malignant prior (S4 ages 0-45, prior 0.15; S5 ages 60-120, prior 0.60), then removed from S2. They therefore differ from S2 in **age, prior and (via the age filter) likely lesion mix**, not prior alone. Achieved image-level malignant fractions are 19.0% and 63.9% (group-level 15.0%/60.1%). Not a pure prior-shift experiment.

## D. What can be reused, what must be rerun
Reuse as baseline (read-only, labeled "baseline_v0"): module1-5 outputs, cache, splits (5 seeds), central_seed0 and fedavg_seed0 checkpoints/metrics, both probe sets.
Rerun: local-only (all sites), central and FedAvg under matched selection criterion if a fair comparison is wanted (new output dirs), FedPer/FedBN/Ditto, anything artifact-related with S6 as a participating training condition, Module 5 correlation report.

## E. Missing relative to the brief (not yet implemented)
Metrics: precision/confusion matrix/CIs. Explanation divergence (11-12), localization and faithfulness (deletion/insertion), artifact conditions (moved, reversed), decomposition with ground-truth validation, selective consistency and forced-consistency training, multi-seed aggregation, statistics, final report, methodology doc, `validate_dataset.py`, new tests listed in section 15.

## F. Implementation plan (incremental; each stage ends with a smoke test before any long run)
| Stage | Work | Cost |
|---|---|---|
| 2 | `scripts/validate_dataset.py` -> `reports/02_dataset_validation.md/json` (counts, class tables, split/leakage checks, mask overlay spot-check, S4/S5 construction diff) | minutes |
| 3a | Fix bug 1; add run metadata + budget logging; add `select_by=mean_site_val_auc` for central; richer metrics; new `results_v1/` output root so baselines stay untouched | small |
| 3b | Local-only, central, FedAvg re-runs at matched criterion on seed 0; then seeds 1-2 | CPU hours |
| 4 | FedPer/FedBN/Ditto real runs + tests for the personal-parameter invariants | CPU hours |
| 5 | Heatmap diagnostics (layer choice, border/padding test, normalization, alignment test, random-model and label-shuffle baselines); no cosmetic fixes | small |
| 6 | New artifact module (corner patch/marker with recorded position, conditions: none/planted/removed/moved/reversed) and S6 as a training client | medium |
| 7 | Divergence metrics + paired design and decomposition validated on planted interventions; report non-identifiable parts as such | medium |
| 8 | Selective consistency (artifact invariance first; lesion term optional given section C) and forced-consistency baseline | CPU hours |
| 9-10 | Evaluation tables with CIs, hypotheses H1-H5 verdicts, README, methodology, final report | medium |

## G. Compute reality
`torch 2.12.0+cpu`, no GPU. The existing central run (10 epochs on ~15k images at 224px) plus FedAvg and the 6 local models took on the order of hours each. Full runs of 6 methods x 3 seeds plus consistency variants will take days on this machine. Needed decision: reduced image size/epochs for the multi-seed sweep, or a GPU.
