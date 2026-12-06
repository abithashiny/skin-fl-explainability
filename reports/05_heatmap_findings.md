# Stage 5: heatmap border investigation (baseline_v0 models: central and FedAvg, seed 0, 224 px, 96 probe images)

Script: `scripts/diagnose_heatmaps.py`. Data: `reports/heatmap_diagnostics/` (`diagnostics.json`, `E3_*.csv`, `heatmap_examples.png`).
No heatmap, model or normalization was changed. Enrichment = share of attribution in the outer 15% frame divided by that frame's area share (51%); 1 = uniform.
One seed, 96 images (S1-S6, 16 each), so every number is descriptive.

## Correction to my earlier audit
The audit used "argmax in the outer 15% frame". That measure is confounded (the frame is 51% of the area, and an argmax is a single noisy pixel).
By the mass-based measure, **IG is not border-heavy** (enrichment 0.70 central, 0.76 FedAvg) and central Grad-CAM is centre-heavy (0.75).

## Findings by candidate cause
| Candidate cause | Evidence | Verdict |
|---|---|---|
| Wrong layer | layer4 (7x7) is the designed Grad-CAM layer; layer3 gives different enrichment (central 0.92, FedAvg 0.92), so conclusions depend on layer | not a bug; a sensitivity to report |
| Wrong target class | FedAvg Grad-CAM enrichment: malignant-score 1.27 (61% of images >1), benign-score 0.74, predicted-class 0.56. Central: 0.75 / 1.04 / 0.54 | **target matters a lot.** The border emphasis is specific to the malignant-class score of FedAvg; the predicted-class maps are not border-heavy. Report the target with every map |
| Normalization | raw vs min-max normalized enrichment identical to 2 decimals | not the cause |
| Misalignment | Shift test: map follows a 32 px image shift (r 0.69-0.75; the random network gives 0.75, so this checks the plumbing, not the model). Flip test is NOT informative (aligned 0.56 vs unaligned control 0.70, because maps are centre-dominated). The repo unit test (heatmap follows a planted bright patch) also passes | no evidence of misalignment; alignment is supported but the flip test could not discriminate |
| Architecture / padding | content-free noise input gives enrichment 1.5-1.8 (trained models); the random-init network is border-enriched at layer3 (1.38) | part of the border tendency is architectural, not learned |
| Image content (vignette / dark corners) | Visual: S3 and S5 images have a black circular vignette; the FedAvg map follows the vignette edge and fills black corners (see figure). Statistically, Grad-CAM enrichment vs border darkness: central rho=+0.25 (p=0.02), FedAvg rho=-0.04 (p=0.69), so no consistent link in the pooled numbers | FedAvg's border maps are visible mainly on vignetted/featureless images, but a general "model uses dark corners" claim is NOT supported by the pooled statistic |
| Integrated Gradients baseline | IG enrichment correlates rho=0.88-0.94 with how much brighter the frame is than the centre, **and 0.94 for a random-init network** | **IG with a black baseline is driven by image brightness, not by learned evidence**: bright skin gets large attribution and the dark lesion gets little (clearly visible in the figure). A baseline effect; try blurred or mean-image baselines before drawing conclusions from IG |
| Planted-artifact shortcut | These baseline models never trained on S6; mass in the ruler region is 0.12x (central) to 0.36x (FedAvg) of its area; only 6 artifact images in the probe set | consistent with no reliance (a negative control only); the real test is the artifact experiment |

## Lesion localization (S3 test, 136 expert-mask images, masks partly loose; descriptive)
Mass inside lesion / lesion area share (1 = uniform):
| Map | mean | median | images >1 |
|---|---|---|---|
| central Grad-CAM | 1.35 | 1.20 | 47% |
| FedAvg Grad-CAM | 0.47 | 0.19 | 15% |
| central IG | 1.40 | 1.20 | 74% |
| FedAvg IG | 1.19 | 1.05 | 61% |
| random-init Grad-CAM | **1.51** | 1.24 | 21% |
| random-init IG | 0.98 | 1.00 | 49% |
**A random network scores 1.51 with Grad-CAM**, because lesions are centred and a centred blob alone overlaps them. A localization score must be compared with this centre-prior baseline; central Grad-CAM (1.35) is not better than it. Central IG (1.40) beats the random IG (0.98) but IG is baseline-driven (above). FedAvg Grad-CAM mostly falls outside the lesion on S3.

## What this means for the project
1. The "corner/border" heatmaps are real for FedAvg's malignant-score Grad-CAM, but they are largely tied to vignetted or featureless images, the target chosen, and architecture; they are not a pipeline bug that I can find.
2. Always report target, layer and baseline; always include a random-model and a centre-prior baseline.
3. Next methodological steps (not done): IG with blurred/mean baselines, deletion/insertion faithfulness, and repeating this on the new 128 px models.
