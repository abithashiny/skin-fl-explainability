# Study 2: suppressing spurious divergence while preserving site divergence (CPU demo scale, FedAvg + S6 client)

Same data, splits, model and S6 test images as study 1; all new runs are in `results_v2/` (study-1 results untouched). Evaluation: `scripts/evaluate_simulation.py` -> `results_v2/eval/seed{0,1}/` (`results.json`, `summary_table.csv`, `objective2_sites.csv`). S1-S3 are dataset-derived partitions (not verified hospitals); S4/S5 are simulated shifts; S6 is a simulated artifact client (S1 + synthetic ruler). No clinical validity is claimed.

## Design
- Arms (all FedAvg, S1/S2/S3/S6 clients, 8 rounds, validation-only checkpoint selection): baseline; control (no S6 client); prediction-only consistency (study 1); **SC-BN** (prediction consistency whose reference pass cannot update BatchNorm statistics); **AUG** (decorrelating augmentation: in the S6 client's *training* data the ruler is inserted with probability 0.5 in both classes, so it carries no label information; no extra loss, no extra forward pass); localised-explanation SC and whole-map-explanation SC (study 1, kept for the explanation checks; whole-map only seed 0).
- Split seeds 0 and 1 (separate results). **Noise floor:** two extra baseline retrains with training seeds 10 and 11 on split seed 0.
- Objective 1 uses S6 test images (clean / planted / reversed / moved); "closure" = share of the baseline's excess ruler effect removed, relative to the no-S6 control. Objective 2 uses clean S1-S5 test sets.

## Objective 1: suppress the ruler (change in P(malignant) when ruler added; images with a ruler)
| Arm | seed 0 dP [95% CI] | closure | flips | AUC planted / reversed | seed 1 dP [95% CI] | closure | flips | AUC planted / reversed |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.172 [0.146, 0.198] | | 26% | 0.920 / 0.774 | 0.230 [0.198, 0.264] | | 36% | 0.922 / 0.754 |
| control (no S6) | -0.030 | | 18% | 0.823 / 0.831 | 0.014 | | 13% | 0.835 / 0.835 |
| pred-only SC | 0.147 | 0.13 | 16% | 0.904 / 0.780 | 0.152 | 0.36 | 13% | 0.917 / 0.808 |
| SC-BN | 0.133 [0.114, 0.152] | 0.19 | 18% | 0.920 / 0.814 | 0.137 [0.115, 0.160] | 0.43 | 17% | 0.917 / 0.807 |
| **AUG** | **0.027 [0.009, 0.046]** | **0.72** | **11%** | **0.880 / 0.841** | **0.032 [0.015, 0.049]** | **0.91** | **6%** | **0.890 / 0.869** |
| localised-expl. SC | 0.124 | 0.24 | 19% | 0.911 / 0.808 | 0.171 | 0.27 | 13% | 0.920 / 0.807 |
Training-seed noise of the baseline itself (split seed 0, three training seeds): dP 0.172, 0.207, 0.226 (range 0.054); flips 24-30%.
**Answer 1:** yes, and the size depends on the method. Consistency losses (pred-only, SC-BN) remove only about 13-43% of the baseline's excess effect, comparable to the noise range between baseline retrains. Decorrelating augmentation removes 72% (seed 0) and 91% (seed 1); its dP is close to, but still above, the no-S6 control (CIs exclude zero), and its reversed-association AUC is much closer to its planted AUC (0.880 / 0.841; 0.890 / 0.869) than the baseline's. This holds for the one artifact (ruler) whose location/appearance the augmentation can generate; it requires knowing the artifact. Moved-ruler dP follows the planted one (`results.json`).

## Objective 2: preserve site divergence (clean test AUC per site)
| Seed 0 | S1 | S2 | S3 | S4 | S5 | corr(mean P, prevalence) | site AUC spread | between-site map TV |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.873 | 0.792 | 0.742 | 0.689 | 0.787 | 0.976 | 0.061 | 0.159 |
| baseline, train seed 10 | 0.879 | 0.761 | 0.765 | 0.786 | 0.820 | 0.962 | 0.044 | 0.123 |
| baseline, train seed 11 | 0.869 | 0.811 | 0.716 | 0.749 | 0.834 | 0.986 | 0.056 | 0.135 |
| control | 0.856 | 0.757 | 0.776 | 0.793 | 0.759 | 0.965 | 0.037 | 0.115 |
| pred-only SC | 0.860 | 0.738 | 0.769 | 0.850 | 0.792 | 0.919 | 0.047 | 0.094 |
| SC-BN | 0.885 | 0.744 | 0.746 | 0.675 | 0.729 | 0.965 | 0.069 | 0.136 |
| AUG | 0.866 | 0.791 | 0.766 | 0.752 | 0.826 | 0.979 | 0.041 | 0.127 |
| Seed 1 | S1 | S2 | S3 | S4 | S5 | corr | spread | map TV |
| baseline | 0.874 | 0.681 | 0.660 | 0.816 | 0.867 | 0.934 | 0.092 | 0.114 |
| control | 0.858 | 0.691 | 0.727 | 0.852 | 0.867 | 0.878 | 0.075 | 0.089 |
| pred-only SC | 0.885 | 0.611 | 0.677 | 0.843 | 0.832 | 0.901 | 0.106 | 0.097 |
| SC-BN | 0.882 | 0.666 | 0.668 | 0.792 | 0.830 | 0.852 | 0.087 | 0.103 |
| AUG | 0.882 | 0.647 | 0.648 | 0.807 | 0.845 | 0.910 | 0.100 | 0.080 |
**The S2 drop investigated:** baselines that differ only in training seed already give S2 AUC 0.761 / 0.792 / 0.811 (range 0.050) and S4 0.689-0.786 (range 0.097). The earlier "S2 cost" of consistency (-0.053, -0.070 for pred-only) is of the same size as this retrain noise in seed 0, so it **cannot be attributed to the method** from two seeds; the paired CIs in `results_v2/s2_analysis/` ignore training-seed variance and therefore overstate certainty. The BN-statistics hypothesis was tested by SC-BN: S2 was 0.744 (seed 0) and 0.666 (seed 1) against pred-only 0.738 and 0.611 and baseline 0.792 and 0.681, a partial but not decisive recovery in seed 1 only. AUG: S2 0.791 / 0.647 vs baseline 0.792 / 0.681 (differences 0.00 and -0.034).
**Answers 2 and 3:** site-level AUC profiles, between-site prediction and map differences, and the tracking of site malignant prevalence by mean predicted probability (correlation 0.85-0.98) remain in the same range for AUG and SC-BN as for the baseline and for baseline retrains; no method collapsed site structure (compare the pred-only seed-0 map TV 0.094 and the localised variant's 0.077, which fell, with the explanation collapse below). No per-site cost larger than the observed retrain noise (about 0.05 AUC on S2, 0.10 on S4) can be demonstrated; smaller costs cannot be excluded. Note this evidence is only as strong as these small test sets (S4/S5: 73-76 images) and says nothing about clinical divergence: the labels and site definitions here cannot establish that any difference is clinically meaningful.

## Explanation maps (Grad-CAM; blurred-baseline Integrated Gradients)
| Arm (seed 0) | null maps | between-image similarity | border enrichment | S3 lesion mass (centre blob 1.78) | Grad-CAM ruler mass/area | IG-blur ruler mass/area |
|---|---|---|---|---|---|---|
| baseline | 49% | 0.03 | 1.23 | 0.65 | 2.17 | 1.38 |
| AUG | 43% | 0.05 | 1.28 | 0.58 | **1.18** | 1.27 |
| SC-BN | 46% | 0.02 | 1.24 | 0.67 | 2.25 | 1.14 |
| pred-only SC | 36% | 0.22 | 1.41 | 0.47 | 2.33 | 1.04 |
| localised SC | 8% | **0.69** | 0.49 | 1.92 | 0.45 | 1.12 |
| whole-map SC | 0% | **0.76** | 1.53 | 0.30 | 1.69 | 1.05 |
**Answer 4:** AUG and SC-BN keep image-specific maps (similarity 0.02-0.05, like the baseline) and AUG lowers Grad-CAM mass on the ruler from 2.17 to 1.18; the two explanation-term variants collapse into image-independent patterns (0.69 and 0.76) and are **rejected**; the localised variant's high lesion mass (1.92) is a centre effect, not lesion evidence. Seed 1: AUG ruler mass 1.82 vs 2.17, localised collapse 0.73. Integrated Gradients with a blurred baseline still gives ruler mass near 1 for all arms (1.0-1.5), so it does not separate the arms; Grad-CAM mass at the ruler is the more informative diagnostic here, but neither is shown to be faithful. About 40-50% of clean malignant-score Grad-CAM maps are all-zero for the baseline and AUG, a limitation for every map-based statement.

## Answers to the six questions
1. **Reduced reliance?** Yes for AUG (closure 0.72 / 0.91, both seeds); only weakly for prediction-level consistency (0.13-0.43, within or close to baseline-retrain noise).
2. **Preserved legitimate site differences?** Not degraded beyond the noise floor for AUG and SC-BN in the metrics measured (per-site AUC, prevalence tracking, between-site prediction/map differences); the evidence is descriptive and low-powered.
3. **Cost on a site?** No cost above retrain noise can be shown. S2 drops for pred-only SC (both seeds) and AUG (seed 1, -0.034) are inside the observed 0.050 retrain range of S2 AUC.
4. **Maps informative?** AUG/SC-BN yes in the sense of not collapsing (they look like the baseline's); explanation losses no (rejected).
5. **Seed consistency:** direction identical in both split seeds for AUG (large effect) and for consistency losses (small effect); per-site AUC changes are not consistent across seeds (e.g. S3, S4).
6. **Hypotheses:** supported: federation transfers the artifact (study 1); a label-decorrelating augmentation of the artifact client suppresses it with preserved clean performance (clean AUC 0.866 / 0.882 vs baseline 0.873 / 0.874). Rejected: explanation-level consistency as implemented (collapse); the BN-contamination explanation of the S2 drop (not supported; the drop is within noise). Left untested: preservation of site-specific explanation differences for personalized FL (FedBN/FedPer) under the new method, a second artifact or nuisance type, Ditto, more than two split seeds, full resolution.

## Limitations
One artifact (the ruler) and its exact generator are known to the training procedure; AUG assumes the artifact can be simulated, so it demonstrates the benefit of knowing the nuisance, not discovery of unknown artifacts. Two split seeds and two extra training seeds on one split only; CIs ignore lesion clustering; S4/S5 tests are tiny; 128 px, 8 rounds, about 2,500 images per source. Unlike consistency losses AUG changes training data, so equal-budget comparisons are by samples processed (50,544 for all), not wall time. "Varying the artifact's label association" at test time is covered by the reversed condition; varying it during training and a second nuisance type were not run.

## Reproduce (PowerShell, project folder)
```
.venv\Scripts\python.exe scripts\analyze_s2_drop.py --out results_v2\s2_analysis
bash scripts/run_study2.sh                      # about 3.5 h, resumable; Git Bash
.venv\Scripts\python.exe scripts\evaluate_simulation.py --seed 0 --out results_v2\eval\seed0
.venv\Scripts\python.exe scripts\evaluate_simulation.py --seed 1 --out results_v2\eval\seed1
.venv\Scripts\python.exe -m pytest -q --basetemp=D:\skin_cancer\skin_fl_explainability\.pytest_tmp\run
```
Configs: `configs/v2_*.yaml`.
