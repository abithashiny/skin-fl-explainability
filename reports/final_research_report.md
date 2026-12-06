# Federated skin-lesion classification: does artifact reliance transfer between sites, and can selective explanation consistency reduce it?

CPU demo-scale study (128 px, about 2,500 images per source, split seed 0 unless stated). All numbers are measured and saved under `results_v1/`; scripts regenerate every table and figure.
No clinical validity is claimed. S1-S3 are source-dataset partitions of ISIC 2019 inferred from lesion-id prefix and image size, not verified hospitals. S4-S6 are **simulated** conditions.

## Abstract
We built a reproducible pipeline for binary (benign/malignant) skin-lesion classification on ISIC 2019 with local, centralized and federated training (FedAvg, FedPer, FedBN), Grad-CAM and Integrated Gradients. A simulated site S6 (a copy of S1 with a synthetic ruler whose presence is label-correlated, P(ruler|malignant)=0.8, P(ruler|benign)=0.2) was used to ask whether federated training transfers a spurious cue.
**Finding 1 (supported, one seed):** when S6 joins federated training, all three methods, including the personalized ones, respond to the ruler; models trained without S6 do not. In FedPer and FedBN the *clean* client (S1, whose images never contain a ruler) reacts as strongly as the S6 client.
**Finding 2 (partly supported):** we implemented *selective explanation consistency* (a model must give the same prediction/explanation for an image with and without, or with a moved, ruler; it never compares sites). At prediction level it reduces the ruler-induced shift in P(malignant) from 0.172 to between 0.147 and 0.123 (paired change down to -0.049, CI [-0.067, -0.031]) and lowers prediction flips from 26% to 12-19%, with clean S6/S1 AUC retained, but it does not reach the level of a model that never saw the ruler (-0.030). A second split seed reproduces the direction (prediction-only: 0.230 -> 0.152, paired change -0.078 [-0.104, -0.052]; localised: -0.058 [-0.083, -0.037]) but the baseline itself varies by 0.058 between seeds, as much as the effect, and S2 own-site AUC falls under SC in both seeds (about -0.05 to -0.07 for the prediction-only variant).
**Finding 3 (negative):** both explanation terms we tried (whole-map and localised) made the explanation maps collapse towards image-independent patterns (between-image map similarity 0.78 and 0.69 against 0.07 for the baseline). Their large gains in "explanation stability" and, for the localised variant, in "lesion mass" are therefore **not** evidence of better explanations. Preservation of legitimate between-site differences was **not tested** for the final variants.

## 1. Introduction and motivation
Federated learning keeps images at their site; explanations (Grad-CAM, IG) are used to inspect what a model relies on. A shortcut present at one site (rulers, ink, vignettes) may be learned there and shipped to every client through the shared parameters, and personalization may or may not stop that. Forcing explanations of different sites to agree is not a remedy (agreement is not correctness, and sites legitimately differ). We therefore study a narrower objective: stability against a *known nuisance intervention*, applied to the same image and the same model.

## 2. Research questions and hypotheses (verdict from the evidence)
| Hypothesis | Verdict |
|---|---|
| Federated training transfers an artifact shortcut from the site that has it to other clients | **Supported** (FedAvg, FedPer, FedBN; one seed; ruler only) |
| Personalized FL (FedPer, FedBN) keeps the artifact site-specific | **Not supported** in this experiment |
| Selective consistency reduces sensitivity to the artifact while keeping performance | **Supported at prediction level (direction replicated in two split seeds, size uncertain); performance kept on S1/S6 clean images but S2 AUC dropped in both seeds** (section 7.4) |
| ... and improves explanations | **Not supported**: maps collapse (section 7.3) |
| Selective consistency preserves legitimate cross-site differences | **Not tested** (the FedBN variant was cancelled once the explanation term collapsed) |
| Forced cross-site consistency harms explanations | **Not tested** (not implemented) |
| Explanation divergence decomposition (population / procedure / artifact) | **Not done** |
| Nicer-looking or more stable maps are not necessarily better | **Observed**: the variants with the best stability numbers have the most collapsed maps |

## 3. Data and simulated sites
- ISIC 2019 training set: 25,331 images; AK excluded (867) leaves 24,464 (8,473 malignant: MEL, BCC, SCC; 15,991 benign: NV, BKL, DF, VASC). Independent recomputation of the label mapping: 0 mismatches. 0 missing files, 0 undecodable in a 500-image sample, 42 exact duplicates removed. `reports/02_dataset_validation.md` (19 PASS, 6 WARN, 0 FAIL).
- Sites: S1 = HAM-like, S2 = BCN-like, S3 = MSK-like (a residual group: images with no lesion-id prefix and neither of the two known sizes). S4/S5 are carved out of S2 by age range and target malignant prior (a composite shift, not a pure prior shift). S6 is S1 plus a ruler, so S1 and S6 are the same lesions and not independent.
- Splits: lesion-grouped, stratified, 70/15/15, seeded; S6 copies S1's split. No leakage found across 5 seeds (full data).
- Demo scale used here (`configs/v1_cpu.yaml`): about 2,500 images per source, 128 px, 3 split seeds, 8 epochs/rounds. Seed-0 sizes (train/val/test): S1 1716/385/399, S2 1135/212/205, S3 1751/374/374, S4 321/70/73, S5 320/88/76, S6 = S1.
- Expert masks exist for 3.2% of images, all in S3, 79% benign, and partly loose (`reports/02_manual_review.md`); they are used only descriptively.

## 4. Methodology
- Model: ImageNet-pretrained ResNet-18, 2 logits. Loss: class-weighted cross-entropy. AdamW lr 1e-4. FedAvg weights = training-set sizes; FedPer keeps the head local; FedBN keeps BatchNorm local.
- Checkpoint selection for every method: mean over sites of validation ROC-AUC; the test set is never used.
- Synthetic artifact (`sfx/data/artifacts.py`): a dark strip with ticks on one image edge, drawn deterministically from (image id, seed). Conditions on the same test images: **clean** (ruler removed), **planted**, **reversed** (association inverted), **moved** (ruler on the perpendicular edge; 7% overlap with the original location). `reports/figures/fig4_ruler_examples.png` shows each condition; the design checks (`results_v1/consistency_eval/seed0/results.json`) confirm: no ruler pixels in the clean condition, identical labels and images across conditions, P(ruler|malignant)=0.794 and P(ruler|benign)=0.227 in the test set.
- Selective explanation consistency (`sfx/train/consistency.py`, `sfx/data/paired.py`): for each training image of the S6 client the same image is rendered with the ruler removed or moved (50/50, random flips shared). Loss = CE(image) + lambda_pred * KL(p(variant) || p(image)) + lambda_cam * L_cam, with the variant as a stop-gradient reference. Both lambdas 1.0, **not tuned**. The CAM is computed in the same forward pass (for this network Grad-CAM at layer4 equals a class activation map; a test checks it equals the reported Grad-CAM). Only the artifact client has pairs; no term ever compares sites. Variants of L_cam: **whole-map** (total-variation distance of the normalised rectified maps), **localised** (attribution mass at the ruler locations must not depend on the ruler), **none** (prediction term only, an ablation).
- Pairs come from the same split by construction (tested: all pair uids are training items, no original image of a test item is used, labels identical, clean variant equal to the cached image).
- Evaluation (`scripts/evaluate_consistency.py`): identical S6 test images for every model; paired bootstrap (1000 resamples, over images, ignoring lesion clustering) for differences.

## 5. Experimental setup and training budget
Training samples processed are identical (50,544 for each four-client FedAvg run); SC runs add one no-gradient forward pass of the variant images for the S6 client, an extra cost that is not in that count (roughly +1/3 forward work on one of four clients). Wall-clock times (baseline 2554 s, whole-map 2137 s, prediction-only 1810 s, localised 1773 s) are **not** comparable because other jobs shared the CPU. Communication per four-client FedAvg run: 2.86 GB (upload + download of all shared parameters, 8 rounds, 4 clients; identical for all variants because only local training differs).

## 6. Baselines: centralized, local, federated (3 clients, seed 0; `fig2_central_vs_federated.png`, `results_v1/tables/results.md`)
Own-site test ROC-AUC: central S1/S2/S3 = 0.875/0.837/0.785; local 0.884/0.778/0.784; FedAvg 0.856/0.757/0.776; FedPer 0.850/0.771/0.772; FedBN 0.878/0.737/0.725. One seed: no ranking is claimed. FedBN is poorly calibrated on S2/S3 (ECE 0.42/0.43; S2 sensitivity 0.10), cause not investigated. Ditto was **not run**. The earlier full-size (224 px) baselines in `results/` are untouched.

## 7. Results

### 7.1 Federation transfers the artifact shortcut (`reports/07_federated_artifact.md`, `fig3_prediction_change.png`)
Change in P(malignant) when a ruler is added (images that carry one, paired, 95% CI): local S6 +0.385; FedAvg without S6 -0.030 [-0.060, 0.001]; FedAvg+S6 +0.172 [0.146, 0.198]; FedPer+S6 client S6 +0.164, client S1 +0.153; FedBN+S6 client S6 +0.178, client S1 +0.161. AUC clean -> planted -> reversed for FedAvg+S6: 0.873 -> 0.920 -> 0.774.

### 7.2 Selective consistency: prediction level (FedAvg with S6 client; 129 test images carry a ruler; `fig6_baseline_vs_sc.png`)
| Model | dP(malignant), ruler added [95% CI] | paired change vs baseline [CI] | flips when ruler removed | AUC planted - reversed | clean AUC / sens / spec / bal.acc / F1 / ECE |
|---|---|---|---|---|---|
| FedAvg+S6 baseline | 0.172 [0.146, 0.198] | | 26.4% | 0.146 | 0.873 / 0.559 / 0.900 / 0.730 / 0.547 / 0.048 |
| + SC prediction term only | 0.147 [0.120, 0.176] | -0.025 [-0.047, -0.002] | 16.3% | 0.124 | 0.860 / 0.603 / 0.876 / 0.740 / 0.547 / 0.058 |
| + SC whole-map | 0.123 [0.103, 0.141] | -0.049 [-0.067, -0.031] | 11.6% | 0.107 | 0.881 / 0.632 / 0.873 / 0.753 / 0.562 / 0.047 |
| + SC localised | 0.124 [0.103, 0.143] | -0.048 [-0.067, -0.029] | 19.4% | 0.103 | 0.879 / 0.676 / 0.861 / 0.769 / 0.575 / 0.041 |
| FedAvg, no S6 (control) | -0.030 [-0.060, 0.001] | | 17.8% | -0.007 | 0.856 / see per-site file |
For the moved ruler the shift is 0.148 (baseline) and 0.143 (prediction-only), 0.134 (whole-map), 0.123 (localised). Clean-image performance is retained (AUC 0.860-0.881 vs 0.873). The effect is a partial reduction (about 14-29% of the baseline's ruler-induced shift) and none of the variants reaches the no-S6 control. Own-site AUCs on S1/S2/S3 for the variants (baseline 0.873/0.792/0.742; whole-map 0.880/0.753/0.758; prediction-only 0.860/0.738/0.769; localised 0.878/0.784/0.753) differ by up to 0.05 on S2; with one training seed we cannot say which differences are noise.

### 7.3 Selective consistency: explanation level, and why it is not a success (`fig5_gradcam_ig_examples.png`, guards in `results.json`)
| Model | Grad-CAM mass on ruler strip / its area (planted) | same strip, clean image | stability TV(clean, planted) | between-image map similarity (Spearman of DIFFERENT images) | border enrichment | S3 lesion mass / area | null maps (malignant images) | agreement with baseline on clean images |
|---|---|---|---|---|---|---|---|---|
| baseline | 2.17 | 0.99 | 0.365 | 0.07 | 1.23 | 0.65 | 12% | |
| + prediction term only | 2.32 | 1.40 | 0.326 | 0.23 | 1.41 | 0.47 | 6% | 0.45 |
| + whole-map | 1.69 | **1.63** | **0.136** | **0.78** | 1.53 | 0.30 | 0% | 0.22 |
| + localised | 0.45 | 0.48 | 0.200 | **0.69** | 0.49 | **1.92** | 0% | 0.24 |
| no-S6 control | 1.39 | 1.26 | 0.323 | 0.06 | 1.31 | 0.55 | 7% | |
(centre-blob reference for lesion mass: 1.78 on the 105 S3 expert-mask test images.)
Reading: the whole-map variant cut instability by 63% (paired TV change -0.255, CI [-0.318, -0.196]) but its maps became nearly the same for every image and border-leaning (it even puts 1.63x the area share on the ruler strip in clean images). The localised variant removed attribution at the ruler locations but pushed the maps into a centred blob (both malignant and benign examples in Figure 5); its lesion-mass value 1.92 is not above a plain centre blob (1.78), so it reflects centre bias, not lesion evidence. Only the prediction-only variant keeps image-specific maps (similarity 0.23), and it changes explanation stability little. **We therefore do not claim that selective consistency improved explanation reliability.** The guards (between-image similarity, border enrichment, null-map rate, lesion mass vs a centre blob, agreement with baseline) were added after the first explanation-level result looked "too good".

### 7.4 Replication with a second training seed
A second training run (split seed 1: different lesion-grouped split, different test images, 369 S6 test images of which 69 malignant and 112 carry a ruler; same configuration) was done for the baseline, the localised variant and the prediction-only variant (whole-map not repeated). Evaluation: `results_v1/consistency_eval/seed1/`. Design checks pass (no ruler pixels in the clean condition, P(ruler|malignant)=0.797, P(ruler|benign)=0.190, moved ruler overlap 7.5%).

| Seed 1 | dP(malignant), ruler added [95% CI] | paired change vs baseline [CI] | flips when ruler removed | AUC planted - reversed | clean AUC / sens / spec / bal.acc / F1 / ECE |
|---|---|---|---|---|---|
| FedAvg+S6 baseline | 0.230 [0.198, 0.264] | | 35.7% | 0.168 | 0.874 / 0.493 / 0.903 / 0.698 / 0.515 / 0.062 |
| + SC prediction term only | 0.152 [0.128, 0.178] | -0.078 [-0.104, -0.052] | 13.4% | 0.108 | 0.885 / 0.623 / 0.903 / 0.763 / 0.610 / 0.057 |
| + SC localised | 0.171 [0.147, 0.197] | -0.058 [-0.083, -0.037] | 12.5% | 0.113 | 0.883 / 0.710 / 0.883 / 0.797 / 0.641 / 0.041 |

Moved ruler: dP 0.217 (baseline), 0.148 (prediction-only), 0.175 (localised).

What replicates: in both split seeds both SC variants reduce the ruler-induced shift in P(malignant) (paired intervals exclude zero), reduce prediction flips and the AUC drop under the reversed association, and keep or slightly raise clean S6/S1 AUC. The size differs by seed (paired change -0.025 / -0.048 in seed 0, -0.078 / -0.058 in seed 1), and so does the baseline itself (0.172 vs 0.230): the **training-seed variability of the baseline (0.058) is as large as the SC effect**, so the exact size of the reduction is uncertain, but the direction was the same in all four comparisons.
Guards replicate too: the localised variant again collapses its maps (between-image similarity 0.74 vs 0.00 for the baseline; border enrichment 0.72; agreement with the baseline's clean maps 0.10; lesion mass 1.13, below the 1.73 centre blob), the prediction-only variant keeps image-specific maps (similarity 0.11, agreement 0.50). Explanation-stability changes: prediction-only -0.061 [-0.101, -0.019], localised -0.203 [-0.247, -0.160] (the latter again reflects collapse).
**A cost that replicates: S2 own-site test AUC drops under SC** (the BCN-like site with the highest malignant prior): prediction-only 0.792 -> 0.738 (seed 0) and 0.681 -> 0.612 (seed 1); localised 0.792 -> 0.784 and 0.681 -> 0.616. S1, S3 and the simulated S4/S5 move in both directions (for example S3 0.742 -> 0.769 / 0.753 in seed 0 and 0.660 -> 0.677 / 0.708 in seed 1). A possible loss of performance on a site with a different class balance would matter for the "preserve legitimate site differences" goal and was not investigated; per-site AUC values are in `A_per_site_test_metrics.csv` for both seeds.

### 7.5 Integrated Gradients
IG with a black baseline follows brightness (its border enrichment correlates 0.88-0.94 with how much brighter the frame is than the centre, including for a randomly initialised network) and assigns almost no attribution to the dark ruler for any model (mass ratio 0.06-0.11), so it cannot test artifact reliance (`reports/05_heatmap_findings.md`, `reports/06_artifact_experiment.md`). IG panels are shown in Figure 5 for illustration only.

## 8. Explanation divergence and heatmap findings
FedAvg's malignant-score Grad-CAM (224 px baseline) is border-enriched (1.27x, 61% of images above 1) but its predicted-class map is not (0.56); central Grad-CAM is centre-heavy (0.75). Part of the tendency is architectural (random network and noise inputs give border enrichment), part tied to vignetted images. A random network scores 1.51x lesion mass with Grad-CAM from centre bias alone, so any localization score needs a centre-prior baseline. No alignment error was found. Cross-site divergence between personalized client models (FedBN baseline, 200 identical clean images): mean total-variation distance between client maps S1-S2 0.63, S1-S3 0.36, S2-S3 0.67; this was not repeated for SC models. A formal decomposition into population, procedure and artifact components was **not** attempted.

## 9. Discussion
1. The simulated shortcut is learned by the S6 client and then used by every federated model, also by clients that never saw it; personalization of the head (FedPer) or of the normalisation layers (FedBN) did not contain it, because the rest of the network is shared.
2. A prediction-level invariance penalty on (image, image-without/with-moved-ruler) pairs reduces but does not remove the reliance in both split seeds, without losing clean S6/S1 performance, but with a replicated drop in S2 AUC that we did not investigate. It is cheap (one extra forward pass on one client).
3. Penalising explanations is dangerous: a model can lower an explanation-distance loss by making its explanation uninformative. Metrics such as stability or "attribution outside the artifact" improve for the wrong reason, and a high lesion-overlap score can be a centre prior. Any such claim needs guards like those in section 7.3.
4. Our two explanation-term designs did not solve this. Plausible next steps (not done): lower lambda_cam, an explicit anti-collapse term or anchoring to the pre-trained map, a different explanation target, more than one training seed.

## 10. Limitations
- One artifact kind (ruler), one simulated site, simple and visually obvious; no claim about other artifacts or real hospitals.
- Demo scale: 128 px, 8 epochs/rounds, ~2,500 images per source; test sets are small (S6 test: 399 images, 68 malignant; S4/S5 test: 73/76 images).
- Two training/split seeds at most (seed 0 for everything; seed 1 only for the baseline and two SC variants, not the whole-map variant); the baseline's own ruler effect differs by 0.058 between the seeds. CIs ignore lesion clustering and training-seed variance, so small differences (for example per-site AUC changes of 0.03) should not be interpreted.
- Untuned lambdas; one value of each.
- Grad-CAM for the malignant score is often all-zero after ReLU (about half of clean benign images); statistics conditioned on non-null maps are conditional.
- Expert masks: 3.2% of images, S3 only, partly loose; no localization claim.
- Not done: Ditto, forced cross-site consistency baseline, divergence decomposition, site-difference preservation for the final SC variants, other artifact types, population-shift (S4/S5) explanation experiments.

## 11. Conclusion and future work
Within this controlled simulation, federated training spread a spurious ruler cue to every client, including personalized ones, and a prediction-level selective-consistency penalty reduced (not eliminated) it while keeping clean performance. Explanation-level penalties, in the two forms tested, produced degenerate maps and are not validated. Future work: replicate over seeds and artifact types, tune the penalty on validation data, add anti-collapse safeguards, test preservation of between-site differences with personalized models, add a forced-consistency baseline and the divergence decomposition, and scale to full resolution.

## Reproduction
See `reports/demo_guide.md`. Key outputs: `results_v1/consistency_eval/seed0/`, `results_v1/runs_s6client*/`, `reports/figures/`.
