# Manual review notes for Stage 2 (written by hand, not generated)

**Mask spot check** (`02_dataset_validation_mask_spotcheck.png`, 12 random masked images, seed 0 sample):
- 9 of 12 outlines follow the visible lesion boundary well.
- 3 of 12 are questionable: `ISIC_0010056` (contour only along the image edge; the lesion fills/exceeds the centre crop),
  `ISIC_0009910` (contour is a loose horizontal band, not the lesion shape), `ISIC_0000310` (contour encloses almost the whole image).
- Conclusion: the ISIC-2018 masks correspond to the right images (ids and sizes agree, outlines mostly fit) but they are
  **not verified ground truth**: roughly a quarter of the sample is loose or truncated by the centre crop.
  Any localization number from them must be labelled "expert masks, S3 only, ~3% of data, partly loose".
- 12 images is a small sample; a larger manual review has not been done.
