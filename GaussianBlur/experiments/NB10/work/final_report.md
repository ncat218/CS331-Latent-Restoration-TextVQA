# Notebook 10 — Multi-severity training

The only training change was Gaussian blur radius assignment. Full Enhancer, OCR-only loss, optimizer, 800 updates, batch size eight, sample order, ROI geometry and Qwen precision were held fixed. Notebook 06 historical no-PSU step 800 is the primary reference; both arms start from the same verified initialization hash.

| Radius | Raw VQA | Fixed800 | Multi800 | Multi−Fixed (pp) | 95% CI (pp) | Fixed OCR CER | Multi OCR CER |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 78.79% | 79.68% | 79.93% | +0.25 | [-0.53, +1.03] | 0.3423 | 0.3312 |
| 1 | 77.49% | 78.18% | 78.55% | +0.37 | [-0.31, +1.11] | 0.3999 | 0.3922 |
| 2 | 68.02% | 69.09% | 68.66% | -0.43 | [-1.19, +0.31] | 0.6205 | 0.6188 |
| 3 | 56.24% | 57.23% | 56.88% | -0.35 | [-1.14, +0.43] | 0.7367 | 0.7369 |
| 4 | 43.36% | 44.30% | 43.98% | -0.32 | [-0.84, +0.13] | 0.8089 | 0.8160 |

## Main findings

- Radius 2: Multi800 − Fixed800 = -0.43 percentage points, CI95 [-1.19, +0.31], Holm-adjusted p=0.5559; CI includes zero.
- Five-radius macro average: -0.10 pp, CI95 [-0.42, +0.23], Holm-adjusted p=0.5784; CI includes zero.
- Four radii outside 2: -0.01 pp, CI95 [-0.38, +0.37].
- Radius-2 OCR: Fixed800 0.6205, Multi800 0.6188; paired CER difference -0.0017, CI95 [-0.0147, +0.0117]. Lower is better.
- Clean radius 0: Fixed800 79.68%, Multi800 79.93%; clean preservation must be judged from this direct comparison.
- Radius-2 blur gap recovered: Fixed800 9.94%, Multi800 5.94%; difference -3.99 percentage points of the gap.
- Best-checkpoint practical comparison at radius 2: Multi best − NB06 best = -0.75 pp, CI95 [-1.47, -0.06]. Selection used the same radius-2 OCR holdout, never TextVQA.

## Interpretation and decision

The evidence does not establish a clear improvement on both locked primary outcomes. Keep Notebook 06 as the reference pending independent confirmation.

OCR and VQA results are distinct outcomes; a CER improvement alone does not prove better answer reasoning. Per-radius tests are secondary and their separate Holm correction appears in `paired_comparison.json`. A CI crossing zero does not establish equivalence. The same image is kept intact in the cluster bootstrap across questions and radii. The previously viewed TextVQA and OCR cohorts make this a retrospective comparison. One training seed cannot quantify seed-to-seed variation. Fixed ROIs from radius 2 isolate the enhancer and do not evaluate ROI-selector robustness. All five tested integer radii were present in multi-severity training. Inference architecture and parameter count are unchanged; training blur generation has extra CPU cost, with measured training time in `dataset_exposure_audit.json`.
