# Notebook 13 ? FiLM versus parameter-matched control

Evaluation: Gaussian blur radius 2, 1,000 locked questions, 200 TextOCR crops. The 1,000-question cohort was viewed in prior notebooks; these are retrospective results.

| Arm | TextVQA soft accuracy | OCR capped macro CER | OCR word accuracy |
|---|---:|---:|---:|
| baseline | 69.20% | 0.6184 | 27.59% |
| film | 68.54% | 0.6184 | 27.71% |
| control | 68.97% | 0.6221 | 27.59% |

## Paired comparisons

- film_minus_baseline: -0.66 percentage points, 95% paired bootstrap CI [-1.38, +0.01], Holm p=0.2424; improved/worsened/unchanged 5/12/983. OCR CER difference -0.0001.
- control_minus_baseline: -0.23 percentage points, 95% paired bootstrap CI [-0.80, +0.27], Holm p=0.4847; improved/worsened/unchanged 4/6/990. OCR CER difference +0.0037.
- film_minus_control: -0.43 percentage points, 95% paired bootstrap CI [-1.08, +0.19], Holm p=0.4488; improved/worsened/unchanged 4/9/987. OCR CER difference -0.0037.

## Conditioning and resources
- Question shuffle changed 4/50 FiLM answers while image, ROI and LLM question stayed fixed. This diagnostic alone does not prove better answers.
- film: 2,102,272 trainable parameters; selected validation-CE checkpoint step 800; train 1.35 h; peak allocated GPU 14.46 GB; last-step residual ratio 0.468, cap fraction 0.742.
- control: 2,102,272 trainable parameters; selected validation-CE checkpoint step 800; train 1.34 h; peak allocated GPU 14.46 GB; last-step residual ratio 0.498, cap fraction 0.975.

## Interpretation

A positive FiLM-minus-control estimate with an interval excluding zero would support question conditioning on this retrospective cohort. Otherwise report uncertainty; a CI containing zero does not prove equivalence. Both branches start from the exact NB06 step-300 checkpoint, train for 800 matched updates on the same OCR/VQA samples, and only their equal-size conditioning generators are trainable. Baseline is not retrained.

The OCR and VQA objectives use the inherited Notebook 07 0.5/0.5 weighting. No localization labels, OCR transcript, answer text or oracle ROI enter inference. ROI source is frozen Qwen grounding fallback, not Vision-RL?. One seed and previously viewed evaluation data limit generalization claims.

## Methodology correction (post-result audit)

The B-versus-C comparison is parameter matched but does **not** cleanly isolate question information. On the four OCR microbatches per update, B receives a zero condition because OCR crops have no question, whereas C receives image-dependent pooled ROI features. Thus C has sample-specific conditioning on all eight microbatches and B on only the four VQA microbatches. Both use the same objective and examples, but the conditioning signal differs. Treat B-C as an exploratory comparison, not a causal estimate of question information alone.

FiLM had lower held-out VQA teacher-forced CE than C (0.8617 versus 0.8729 at step 800), but lower retrospective soft accuracy (68.54% versus 68.97%). This is direct evidence that this validation CE did not rank the two arms by the target metric in this run. The last 100 training updates had mean residual-cap fractions 0.656 (B) and 0.909 (C), so cap saturation is substantial, especially for C. The question-shuffle diagnostic changed only 4/50 generated answers; this measures answer sensitivity, not all feature sensitivity.
