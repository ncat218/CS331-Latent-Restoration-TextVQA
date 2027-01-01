# Notebook 16 ? Enhancer ? LoRA

Historical cohort: 1000 unique images and questions; Gaussian blur radius 2; original NB06 adaptive image preprocessing. Precision: vision_fp32_lm_bf16.

## Main results

| Arm | Soft accuracy | Exact match | Mean latency (s) | Global/ROI tokens |
|---|---:|---:|---:|---:|
| A | 67.88% | 60.00% | 0.96 | 936.2/284.5 |
| B | 69.08% | 61.50% | 0.93 | 936.2/284.5 |
| C | 67.85% | 60.60% | 1.00 | 936.2/284.5 |
| D | 67.94% | 60.60% | 0.98 | 936.2/284.5 |
| E | 67.49% | 59.80% | 1.00 | 936.2/284.5 |
| F | 68.56% | 61.00% | 0.98 | 936.2/284.5 |

## Paired differences

| Comparison | Difference (pp) | 95% CI (pp) | Win/Loss/Tie | Holm p |
|---|---:|---:|---:|---:|
| B-A | +1.20 | [-0.04, +2.42] | 37/23/940 | 0.2715 |
| C-A | -0.03 | [-1.94, +1.93] | 85/81/834 | 1.0000 |
| F-B | -0.52 | [-2.41, +1.35] | 69/77/854 | 1.0000 |
| F-C | +0.71 | [-0.27, +1.73] | 21/16/963 | 0.6751 |
| D-C | +0.09 | [-0.63, +0.82] | 11/9/980 | 1.0000 |
| E-F | -1.07 | [-1.97, -0.23] | 9/21/970 | 0.0918 |

Interaction (F?B)?(C?A): -0.49 pp; CI [-2.01, +1.01] pp; paired sign-flip p=0.5417.

## Limits

This historical validation cohort was used in earlier notebooks. The image-token count varies because the user selected original NB06 preprocessing. BF16 language weights required fresh A/B evaluation; previous FP16 predictions were not reused.

Clean-image behavior was evaluated separately on the same 1,000 questions and is reported below. Answer-prior attribution remains unresolved without an image-level control.

## Exploratory question families

Family labels below use question keywords only; they are not human ground truth. Intervals are descriptive and no subgroup hypothesis was prespecified.

| Family | n | C?A (pp) | F?B (pp) |
|---|---:|---:|---:|
| color | 9 | -7.78 | +2.22 |
| explicit_text | 153 | -0.39 | -2.16 |
| number_time_count | 199 | +2.66 | +2.26 |
| other | 639 | -0.67 | -1.03 |

The full paired answer changes are in `metrics/changed_cases_F_vs_B.csv`. Whether changes reflect improved visual reading or learned answer priors cannot be resolved from keyword groups and predictions alone; image-level verification or a dedicated image-control experiment is needed.

## Secondary: checkpoint chosen by internal dev loss

Checkpoint selection used 100 image-disjoint train-split dev questions, never the historical evaluation scores. Primary findings above remain fixed step 800.

| Adapter | Dev-selected step | Dev answer-token CE |
|---|---:|---:|
| raw | 200 | 0.3439 |
| enhanced | 400 | 0.3429 |

| Contrast | Difference (pp) | 95% CI (pp) |
|---|---:|---:|
| best_C-A | +1.05 | [-0.81, +2.91] |
| best_F-B | -0.18 | [-1.95, +1.63] |
| best_F-best_C | -0.03 | [-1.18, +1.09] |

## Secondary clean-image check

Same historical 1,000 questions, locked ROI, adapters trained only on blur radius 2. This check was not used for tuning.

| Arm | Clean soft accuracy |
|---|---:|
| A | 78.53% |
| B | 79.56% |
| C | 78.48% |
| D | 78.03% |
| E | 77.75% |
| F | 78.07% |

| Paired contrast | Difference (pp) | 95% CI (pp) |
|---|---:|---:|
| C-A | -0.05 | [-1.93, +1.85] |
| F-B | -1.49 | [-3.36, +0.38] |
| E-A | -0.78 | [-2.58, +1.01] |
| D-B | -1.53 | [-3.37, +0.32] |

## Overall interpretation and completion status

- All six fixed step-800 blur configurations have 1,000 unique predictions and paired analysis. Both LoRA adapters completed training. The dev-selected and clean-image supplementary evaluations also have 1,000 predictions per configuration.
- LoRA on raw features (C-A: -0.03 pp) and LoRA on enhanced features (F-B: -0.52 pp) do not show an accuracy gain. The interaction is -0.49 pp, CI [-2.01, +1.01]; no evidence that LoRA exploits restored ROI tokens better.
- The NB06 Enhancer without LoRA (B: 69.08%) remains the most defensible accuracy/resource choice in the fixed-step primary experiment. LoRA trains 3,686,400 parameters; the fixed-step LoRA arms do not outperform B. The dev-selected D reaches 69.61%, but is secondary and its difference versus B is uncertain.
- Clean-image F-B is -1.49 pp, CI [-3.36, +0.38]; a possible decrease, not conclusive. The exploratory number/time/count subgroup shows positive differences, but it cannot establish improved visual reading. Answer-prior versus image-grounded change is unresolved.
- A new 1,000-question cohort proven never exposed in earlier project work was not certified. All accuracy claims here remain retrospective on the historical cohort; no independent confirmation is claimed.
