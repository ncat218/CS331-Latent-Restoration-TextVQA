# NB16 supplementary validation

Confirmation cohort: 643 unique TextVQA val images absent from on-disk inference-like artifacts; external/manual exposure cannot be certified.

## Confirmation, blur radius 2

| Arm | Accuracy |
|---|---:|
| A | 68.51% |
| B | 69.49% |
| C | 70.76% |
| D | 70.90% |
| E | 71.38% |
| F | 70.86% |

| Contrast | Delta (pp) | 95% CI (pp) |
|---|---:|---:|
| B-A | +0.98 | [-0.47, +2.46] |
| C-A | +2.26 | [+0.20, +4.37] |
| F-B | +1.37 | [-0.73, +3.45] |
| F-C | +0.09 | [-1.15, +1.37] |
| D-C | +0.14 | [-1.01, +1.32] |
| E-F | +0.53 | [-0.73, +1.80] |

Interaction (F-B)-(C-A): -0.89 pp, CI [-2.60, +0.79] pp.

## Image-content controls

200 historical questions selected by the original F-B answer/score changes. Gray replaces both images with flat RGB 128 at the same sizes; other-image replaces both with a deterministic different question image/ROI. These are invalid question-image pairs; original-GT matching and answer stability are diagnostics, not TextVQA accuracy.

| Image control | Measure | F-B delta (pp) | 95% CI (pp) |
|---|---|---:|---:|
| gray | stability | +3.00 | [-0.50, +6.50] |
| gray | original_gt_match | +1.80 | [-1.45, +5.25] |
| other_image | stability | +0.00 | [-3.50, +3.50] |
| other_image | original_gt_match | +1.60 | [-1.05, +4.35] |

These controls cannot by themselves prove whether a specific changed answer came from visual reading or a learned answer prior.
