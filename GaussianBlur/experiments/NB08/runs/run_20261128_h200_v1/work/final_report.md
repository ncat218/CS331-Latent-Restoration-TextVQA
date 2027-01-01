# Notebook 08 final report

Three architectures were trained fresh for 800 OCR-only updates each on the same H200 runtime, using the same ordered samples and independent optimizers. The fresh Full initialization after loading Qwen matched the historical Notebook 06 initialization hash. Historical trained weights were kept for provenance and were not loaded into these arms.

## Fixed-step primary results

| Architecture | Capped macro CER ↓ | TextVQA accuracy ↑ | Trainable parameters |
|---|---:|---:|---:|
| A Full | 0.6223 | 69.08% | 12,900,353 |
| B Single level | 0.6286 | 69.06% | 5,003,777 |
| C No spatial | 0.6222 | 69.07% | 12,896,257 |

## Holdout-selected secondary results

| Architecture | Selected step | Capped macro CER ↓ | TextVQA accuracy ↑ |
|---|---:|---:|---:|
| A Full | 300 | 0.6196 | 68.93% |
| B Single level | 800 | 0.6286 | 69.06% |
| C No spatial | 800 | 0.6222 | 69.07% |

## Paired comparisons

- full_minus_single_level: VQA +0.02 pp, image-cluster CI95 [-0.77, +0.82] pp; capped CER -0.0063, CI95 [-0.0231, +0.0096].
- full_minus_no_spatial: VQA +0.01 pp, image-cluster CI95 [-0.64, +0.65] pp; capped CER +0.0001, CI95 [-0.0070, +0.0068].

Primary two-sided image-cluster sign-flip tests with Holm correction:
- full_minus_single_level: raw p=0.9853, Holm p=1.0000.
- full_minus_no_spatial: raw p=0.9650, Holm p=1.0000.
- Efficiency rule for B Single level: does not pass; VQA lower bound -0.82 pp, CER upper bound +0.0231, latency ratio 1.000.
- Efficiency rule for C No spatial: does not pass; VQA lower bound -0.65 pp, CER upper bound +0.0070, latency ratio 0.998.

**Protocol-based provisional choice:** A Full. This retrospective single-seed choice needs independent confirmation.

## Interpretation

These cohorts have been viewed in earlier notebooks. One training seed and retrospective evaluation do not establish generalization. A CI containing zero does not establish equivalence. The best-checkpoint secondary comparison uses potentially different steps and is reported separately in the CSV/JSON artifacts.

Historical Notebook 06 no-PSU/best.pt remains a separate prior result; it is not the Full matched-step arm in this experiment.

Checkpoint files are stored separately under `work/checkpoints/{arm}/` including step_800.pt, best.pt, last.pt and step_100..800.pt. The results ZIP omits large weight files but preserves their paths in parameter_comparison.csv.
