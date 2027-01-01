# Notebook 13b - VQA-only FiLM versus matched control

Evaluation: Gaussian blur radius 2, 1,000 locked questions, 200 TextOCR crops. The 1,000-question cohort was viewed in prior notebooks; these are retrospective results.

| Arm | TextVQA soft accuracy | OCR capped macro CER | OCR word accuracy |
|---|---:|---:|---:|
| baseline | 69.20% | 0.6184 | 27.59% |
| film | 68.44% | 0.6179 | 27.59% |
| control | 68.42% | 0.6215 | 26.31% |

## Paired comparisons

- film_minus_baseline: -0.76 percentage points, 95% paired bootstrap CI [-1.52, -0.05], Holm p=0.1572; improved/worsened/unchanged 5/13/982. OCR CER difference -0.0005.
- control_minus_baseline: -0.78 percentage points, 95% paired bootstrap CI [-1.65, -0.01], Holm p=0.1572; improved/worsened/unchanged 7/15/978. OCR CER difference +0.0031.
- film_minus_control: +0.02 percentage points, 95% paired bootstrap CI [-0.50, +0.51], Holm p=1.0000; improved/worsened/unchanged 4/4/992. OCR CER difference -0.0036.

## Conditioning and resources
- Question shuffle changed 6/100 FiLM answers while image, ROI and LLM question stayed fixed. This diagnostic alone does not prove better answers.
- film: 2,102,272 trainable parameters; evaluated fixed checkpoint step 800 (validation-CE best step 800); train 0.00 h; peak allocated GPU 14.46 GB; last-step residual ratio 0.424, cap fraction 0.493.
- control: 2,102,272 trainable parameters; evaluated fixed checkpoint step 800 (validation-CE best step 700); train 1.00 h; peak allocated GPU 14.46 GB; last-step residual ratio 0.410, cap fraction 0.456.

## Interpretation

Both adapters were trained on the same eight question-bearing VQA samples per update, from the same NB06 step-300 checkpoint, with the same 800 updates and only equal-size conditioning generators trainable. The primary checkpoint is fixed at step 800. FiLM-versus-control compares question conditioning with image conditioning; because the input modalities differ, it is not a pure test of semantic question alignment. A CI containing zero does not prove equivalence. Differences from the untrained historical baseline also include 800 additional updates.

Training used VQA teacher-forced CE only. OCR was evaluated afterward to measure reading retention; no OCR sample, localization label, transcript, answer text or oracle ROI enters the adapter training or inference conditioning. ROI source is frozen Qwen grounding fallback, not Vision-RL2. One seed and the previously viewed evaluation cohort limit generalization claims. Validation CE and TextVQA soft accuracy are distinct outcomes.
