# Notebook 09 — Cross-severity Gaussian blur robustness

Inference-only. The checkpoint is Notebook 06 `no_psu/best.pt` step 300, SHA-256 `57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54`. The same locked 1,000 TextVQA questions and 200 TextOCR crops are used at radii 0, 1, 2, 3, 4. ROI coordinates come from radius-2 grounding and never change.

| Radius | Raw VQA | Enhanced VQA | Gain (pp) | 95% CI (pp) | Raw CER | Enhanced CER |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 78.79% | 79.57% | +0.78 | [-0.24, +1.82] | 0.4131 | 0.3296 |
| 1 | 77.49% | 77.97% | +0.48 | [-0.60, +1.57] | 0.4476 | 0.3997 |
| 2 | 68.02% | 69.20% | +1.18 | [+0.01, +2.38] | 0.6693 | 0.6184 |
| 3 | 56.24% | 57.10% | +0.86 | [-0.41, +2.12] | 0.8060 | 0.7506 |
| 4 | 43.36% | 44.30% | +0.94 | [-0.14, +2.02] | 0.8692 | 0.8157 |

## Answers

- Unseen radii 1, 3, 4: r=1 gain +0.48 pp (paired CI includes zero); r=3 gain +0.86 pp (paired CI includes zero); r=4 gain +0.94 pp (paired CI includes zero).
- Clean images: TextVQA +0.78 pp (paired CI includes zero); OCR CER difference -0.0835, CI95 [-0.1202, -0.0500].
- Largest observed TextVQA gain: radius 2, +1.18 pp. This is descriptive, not a checkpoint/parameter selection.
- At radius 2, same-cohort raw clean accuracy 78.79%; blur gap +10.77 pp; enhancement gain +1.18 pp; gap recovered 10.956360259981441%.
- VisionGuard clamp fraction by radius: r=0: 2.70%, r=1: 14.40%, r=2: 10.00%, r=3: 0.30%, r=4: 0.00%.
- OCR and VQA curves are reported separately; OCR improvement alone does not prove transfer to question answering.
- Radius-2 exact-answer agreement with Notebook 07 outputs: {'baseline': 0.996, 'reference': 0.995}.

## Limits and decision

Fixed ROIs isolate blur severity after grounding. This does not measure how ROI selection itself degrades at unseen blur levels. The TextVQA cohort was previously viewed; all findings are retrospective. This experiment has one checkpoint and no new training seed. It does not test motion blur, defocus blur, JPEG artifacts or real-world blur. A multi-degradation training or gating study would require an independent test and cannot be justified solely by these five retrospective points.

All paired VQA differences use image-cluster bootstrap. The five two-sided tests have Holm-adjusted p-values in `paired_comparison.json`; a CI including zero is not equivalence.
