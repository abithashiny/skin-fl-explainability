# Federated runs with S6 (planted ruler) as a 4th client: FedAvg, FedPer, FedBN

Config `configs/v1_cpu_s6client.yaml` (clients S1, S2, S3, S6; otherwise identical to `v1_cpu.yaml`: 128 px, demo scale, 8 rounds, seed 0).
Runs: `results_v1/runs_s6client/{fedavg,fedper,fedbn}_seed0/` (+ `run_meta.json` with budgets), tables `results_v1/tables_s6client/`, artifact experiment `results_v1/artifact_experiment_s6client/`.
Same paired design and the same 399 S6 test images as `06_artifact_experiment.md`. One seed; CIs are paired bootstrap over images (lesion clustering ignored).
Note S6 is a copy of S1 with the ruler, so the S1 and S6 clients hold the same lesions; S1's own images never contain a ruler.

## Own-site test AUC (S6 as a client vs. the earlier 3-client runs)
| Method | S1 | S2 | S3 | S6 |
|---|---|---|---|---|
| FedAvg, 3 clients | 0.856 | 0.757 | 0.776 | 0.823 (not a client) |
| FedAvg + S6 client | 0.873 | 0.792 | 0.742 | **0.920** |
| FedPer + S6 client | 0.871 | 0.785 | 0.746 | 0.919 |
| FedBN + S6 client | 0.856 | 0.734 | 0.727 | 0.901 |
S6 test AUC is about 0.05 above S1's in every S6-client run (0.920 vs 0.873, 0.919 vs 0.871, 0.901 vs 0.856) although the lesions are the same: that gap is the ruler. FedBN keeps its calibration problems on S2/S3 (ECE 0.34-0.43), unchanged by S6.

## Does the shortcut get in? (artifact-bearing S6 test images; paired planted vs clean)
| Model | AUC clean -> planted -> reversed | mean dP(malignant) when ruler added [95% CI] | pred. flips when ruler removed | Grad-CAM mass in ruler region / area (planted vs clean; new vs old position when moved) |
|---|---|---|---|---|
| (earlier) local_S6 | 0.848 -> 0.915 -> 0.647 | +0.385 [0.333, 0.436] | 43% | 1.93 vs 1.04; 1.94 vs 0.82 |
| (earlier) FedAvg, no S6 | 0.856 -> 0.823 -> 0.831 | -0.030 [-0.060, 0.001] | 18% | 1.39 vs 1.26; 1.55 vs 1.09 |
| FedAvg + S6 | 0.873 -> 0.920 -> 0.774 | **+0.172** [0.146, 0.198] | 26% | 2.10 vs 0.97; 2.18 vs 0.86 |
| FedPer + S6, client S6 model | 0.870 -> 0.919 -> 0.779 | +0.164 [0.141, 0.188] | 19% | 2.33 vs 1.01; 2.28 vs 0.91 |
| FedPer + S6, **client S1 model** | 0.871 -> 0.917 -> 0.788 | +0.153 [0.130, 0.177] | 19% | 2.23 vs 1.08; 2.20 vs 0.92 |
| FedBN + S6, client S6 model | 0.843 -> 0.901 -> 0.734 | +0.178 [0.141, 0.217] | 20% | 3.02 vs 0.91; 2.90 vs 0.79 (only 20 valid pairs) |
| FedBN + S6, **client S1 model** | 0.856 -> 0.895 -> 0.772 | +0.161 [0.128, 0.195] | 17% | 2.02 vs 1.37; 2.03 vs 1.10 |

## Reading (one seed; descriptive)
1. **Adding a client whose data contains a label-correlated artifact makes every federated model use it.** All five S6-client models show the same signature as the locally trained S6 model, with a smaller size (dP +0.15 to +0.18 vs +0.385 local; the other clients dilute it): AUC up with the planted ruler, AUC well below clean when the association is reversed, and Grad-CAM mass that sits on the ruler and follows it to the new edge. The same methods without S6 show none of this.
2. **Personalization did not shield the clean client in this experiment.** The S1 client's FedPer and FedBN models (S1's own data has no ruler) respond to the ruler as strongly as the S6 client's (dP +0.153 / +0.161). FedPer shares the whole backbone and FedBN everything except BatchNorm, so a feature learned from the S6 client reaches the other clients; only a local head or BN statistics are not enough to prevent that. This bears on H3 (personalized FL preserves site-specific behaviour): the artifact is **not** kept site-specific by FedPer or FedBN here.
3. The reliance is position-insensitive here too (moved AUC 0.89-0.91 vs planted 0.90-0.92).
4. The ruler is simple (dark strip with ticks). Whether subtler artifacts transfer the same way is untested.

## Caveats
- One seed, one artifact type, 8 rounds at 128 px. FedAvg + S6 took 43 min because other jobs shared the CPU; wall-times in `run_meta.json` are not comparable across runs.
- Grad-CAM valid pairs (non-zero map in both conditions) range from 20 to 92 of 114, so those ratios are conditional; the prediction-based numbers use all images and are the safer evidence.
- S1 and S6 share lesions, so the S1/S6 comparison is a controlled contrast but those two clients are not independent data.
- No significance claim between methods (FedAvg vs FedPer vs FedBN): their intervals overlap.
