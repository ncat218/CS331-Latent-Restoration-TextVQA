# Notebook 18b interim report

## Verified data and method
The original NB06 no-PSU Enhancer checkpoint is step 300 and SHA256 57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54. The NB06 training pool has 553,112 eligible word positions on 19,354 images. The historical run used 800 updates at effective batch 8, or 6,400 crop exposures. The fixed OCR dev set has 150 images/crops. The matched TextVQA evaluation has 1,000 questions on 1,000 images.

Tuan LR4 is verified from qlrg/data.py, SHA256 7948f7c5ea344f893b3f762fd033966f6b6d306bb8a77857159f1adba511e4d8: Pillow 11.3.0 BICUBIC resize to floor(W/4),floor(H/4), then BICUBIC back to original dimensions. Both degradation arms use the same clean JPGs and ROI coordinates. No replacement LR4 dataset was invented.

The 6,400 training exposure seeds map to 6,400 distinct TextOCR annotation IDs and images. Dev has 150 distinct annotation IDs and images. Train/dev/eval image intersections are zero. Evaluation ROI: 980 cropped and 20 full-image fallbacks; all 1,000 geometries are in bounds.

## Execution
The LR4 preflight passed image rendering, OCR target construction, finite loss and finite enhancer gradients at 10.12 GB peak allocated GPU memory. The paired 800-step Blur and LR4 jobs have been submitted separately. Named checkpoints at step 300 and 800 are saved in addition to NB06-style best and last. The original trainer logic differs only by these two save calls.

A0-A3 zero-shot evaluation was submitted as a two-question preflight. Full evaluation, cross-degradation matrix, clean-ROI oracle, OCR evaluation, extended training and statistics remain pending. No accuracy claim can be made yet. Notebook 18 jobs were not modified.

## Current conclusions
1. Zero-shot transfer to LR4: pending 1,000-question evaluation.
2. LR4-specific retraining gain: pending B2 training and cross-evaluation.
3. Blur versus LR4 matched-budget difference: pending.
4. Extended training convergence: pending.
5. Clean-ROI oracle gap recovery: pending.
6. Generalization to a second degradation: not established yet.
7. Known limits: one initial seed is planned, fixed historical 1,000-question cohort, and 20 full-image fallback cases. Actual visual token counts will be reported after inference.

## Native LR4 preprocessing distinction
Tuan's native Qwen configuration uses min_pixels=3136, max_pixels=786432, BF16, fast processor, one-image prompt and repetition_penalty=1.05. NB06 uses a different two-image global-plus-ROI prompt and image processor limits. P1 therefore isolates the LR4 image degradation within the NB06 method. P2 native Tuan preprocessing is a separate future evaluation and must not be mixed with P1.
