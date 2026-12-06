# Controlled artifact experiment (v1 demo scale: 128 px, seed 0, one artifact type = ruler)

Script `scripts/artifact_experiment.py`; outputs in `results_v1/artifact_experiment/` (`artifact_experiment.json`, `prediction_effects.csv`, `paired_examples.png`).
Paired design: the same 399 S6 test images (68 malignant) under four conditions: **none** (clean), **planted** (as trained: P(art|malignant)=0.79, P(art|benign)=0.23 in this test set), **flipped** (association reversed), **moved** (the ruler on the perpendicular edge; overlaps the original position only at the corner, 7%).
32% of images carry a ruler under "planted"; the artifact covers a median 7.4% of the image.
Models: local_S6 (trained with the artifact), local_S1 (same lesions and splits, no artifact), central and FedAvg (never saw S6). One seed; 95% CIs are paired bootstrap over images (they ignore lesion clustering, so are slightly optimistic).

## Prediction effects
| Model | AUC none | planted | flipped | moved | dAUC planted-none [95% CI] | mean dP(malignant) planted-none [CI] | pred. class flips when ruler removed (images with ruler) |
|---|---|---|---|---|---|---|---|
| local_S6 (artifact in training) | 0.848 | 0.915 | 0.647 | 0.915 | **+0.067** [0.024, 0.107] | **+0.125** [0.101, 0.149] | **43%** |
| local_S1 (control) | 0.884 | 0.837 | 0.881 | 0.838 | -0.048 [-0.076, -0.020] | -0.017 [-0.028, -0.007] | 14% |
| central | 0.875 | 0.853 | 0.863 | 0.855 | -0.022 [-0.040, -0.003] | -0.013 [-0.025, -0.001] | 14% |
| FedAvg | 0.856 | 0.823 | 0.831 | 0.829 | -0.033 [-0.065, -0.001] | -0.010 [-0.019, 0.000] | 18% |

Reading:
- **local_S6 relies on the ruler.** Its AUC rises when the ruler matches the training association, collapses to 0.647 (below its clean-image AUC) when the association is reversed, and its malignant probability moves +0.35 on malignant and +0.08 on benign images when a ruler is added. Among images that carry a ruler, adding it changes P(malignant) by +0.385.
- The reliance is **not tied to one position**: with the ruler on the perpendicular edge the AUC (0.915) and the probability shift (+0.381) are the same as in the planted position. The model detects the ruler, not its location. (Per image it varies: see the second row of the figure, P 0.92 planted vs 0.47 moved.)
- Controls are different in kind: models that never trained on the artifact lose a little AUC (0.02-0.05) when a ruler is added; a ruler is a mild distribution shift for them, and in the opposite direction from local_S6. So an AUC change by itself is not reliance; the sign and the flipped condition are what distinguish them.
- local_S6 has a lower clean-image AUC than local_S1 (0.848 vs 0.884) on identical images, consistent with the shortcut displacing lesion features. This is a single-seed comparison of two different models; not tested for significance.

## Explanation effects (Grad-CAM layer 4, malignant score; 114 artifact-bearing images, stratified by label)
Attribution mass inside the artifact region / its area share (1 = uniform):
| Model | planted image | same region, clean image | moved image, at new position | moved image, at old position | paired diff planted-clean [CI] (valid pairs) |
|---|---|---|---|---|---|
| local_S6 | **1.93** | 1.04 | **1.94** | 0.82 | **+0.35** [0.07, 0.63] (51 of 114) |
| local_S1 | 0.89 | 1.09 | 1.06 | 0.90 | -0.29 [-0.44, -0.14] (71) |
| central | 0.74 | 0.97 | 0.76 | 0.67 | -0.20 [-0.38, -0.01] (62) |
| FedAvg | 1.39 | 1.26 | 1.55 | 1.09 | -0.22 [-0.39, -0.03] (86) |
- In local_S6 the Grad-CAM mass is enriched at the ruler, **follows the ruler when it is moved** (1.94 at the new edge vs 0.82 at the old one), and is absent for the clean image. The controls show no such pattern. FedAvg's high values are its general edge enrichment (clean image already 1.26), see `05_heatmap_findings.md`.
- **Caveat:** pairs with a non-zero map in both conditions are only 51-86 of 114 (a ReLU Grad-CAM for the malignant score is all zero when the evidence is negative), so these intervals are conditional on that and are not population estimates.
- Map divergence 1-Spearman(clean, planted): local_S6 0.57, FedAvg 0.50, central 0.40, local_S1 0.36. Divergence is highest for the model that uses the artifact, but this is a descriptive ordering, not a test.
- **Integrated Gradients is not usable for this question.** Its black baseline gives almost no attribution to the dark ruler (mass ratio 0.06-0.11 for every model, including controls), so it cannot see the artifact. This is the baseline effect found in `05_heatmap_findings.md`. IG results are in the JSON for completeness but should not be read as "the model ignores the ruler".

## What this does and does not show
- Supported (this seed, this artifact): a model trained where a ruler is label-correlated uses it; that shows in predictions (paired, with controls and a reversed-association test) and in Grad-CAM mass that follows the ruler.
- Not shown: anything about federated training. central/FedAvg never saw S6, so they are only negative controls. The needed next experiment is FedAvg/FedPer/FedBN with S6 as an additional client, then selective-consistency training.
- Single seed, one artifact kind, small test set (68 malignant), clustering ignored in CIs.
- The three example rows in the figure are the first stratified picks (all benign), not selected by outcome, but they are not a random sample either.
