# Notebook 12 - CAM-inspired text-aware latent refinement

All new arms use the same historical 6,400 OCR sample presentations, radius-2 blur, frozen Qwen, 800 updates, and the same Full Enhancer initialization. The nine new configurations test word-polygon mask supervision, direct/context-preserving gating, synthetic glyph supervision, residual fusion, regular attention and deformable attention. E0 and H0 are controlled additional branches.

| Arm | TextVQA soft accuracy | OCR capped macro CER |
|---|---:|---:|
| raw | 68.02% | 0.6693 |
| a800 | 68.99% | 0.6205 |
| a_best | 69.20% | 0.6184 |
| b800 | 68.72% | 0.6232 |
| c800 | 68.69% | 0.6164 |
| d800 | 68.87% | 0.6199 |
| e0800 | 68.95% | 0.6191 |
| e800 | 68.96% | 0.6225 |
| f800 | 68.79% | 0.6235 |
| g800 | 68.96% | 0.6169 |
| h800 | 68.93% | 0.6138 |
| h0800 | 68.99% | 0.6138 |
| b_best | 68.94% | 0.6111 |
| c_best | 68.87% | 0.6158 |
| d_best | 68.94% | 0.6137 |
| e0_best | 68.74% | 0.6200 |
| e_best | 69.15% | 0.6172 |
| f_best | 68.86% | 0.6200 |
| g_best | 68.96% | 0.6169 |
| h_best | 68.82% | 0.6121 |
| h0_best | 68.91% | 0.6189 |

## Planned paired comparisons

- b_minus_a: -0.27 pp, CI95 [-0.77, +0.22] pp, Holm p=1.0000; OCR capped CER difference +0.0027.
- c_minus_b: -0.03 pp, CI95 [-0.62, +0.55] pp, Holm p=1.0000; OCR capped CER difference -0.0067.
- d_minus_c: +0.18 pp, CI95 [-0.29, +0.67] pp, Holm p=1.0000; OCR capped CER difference +0.0035.
- e_minus_a: -0.03 pp, CI95 [-0.41, +0.31] pp, Holm p=1.0000; OCR capped CER difference +0.0020.
- f_minus_e: -0.17 pp, CI95 [-0.62, +0.28] pp, Holm p=1.0000; OCR capped CER difference +0.0009.
- g_minus_f: +0.17 pp, CI95 [-0.36, +0.75] pp, Holm p=1.0000; OCR capped CER difference -0.0065.
- h_minus_g: -0.03 pp, CI95 [-0.60, +0.54] pp, Holm p=1.0000; OCR capped CER difference -0.0031.
- e_minus_e0: +0.01 pp, CI95 [-0.46, +0.48] pp, Holm p=1.0000; OCR capped CER difference +0.0034.
- h_minus_h0: -0.06 pp, CI95 [-0.67, +0.55] pp, Holm p=1.0000; OCR capped CER difference +0.0000.

## Answers to the study questions

1. **Binary segmentation supervision (B versus A):** -0.27 percentage points TextVQA (image-cluster CI95 [-0.77, +0.22]; Holm p=1); OCR capped CER difference +0.0027. Result: inconclusive at the predeclared threshold.
2. **Direct residual gating (C versus B):** -0.03 percentage points TextVQA (image-cluster CI95 [-0.62, +0.55]; Holm p=1); OCR capped CER difference -0.0067. Result: inconclusive at the predeclared threshold.
3. **Context-preserving versus direct gating (D versus C):** +0.18 percentage points TextVQA (image-cluster CI95 [-0.29, +0.67]; Holm p=1); OCR capped CER difference +0.0035. Result: inconclusive at the predeclared threshold.
4. **Class-aware synthetic glyph supervision (E versus E0):** +0.01 percentage points TextVQA (image-cluster CI95 [-0.46, +0.48]; Holm p=1); OCR capped CER difference +0.0034. Result: inconclusive at the predeclared threshold. Both target types are approximations; this is not a test against character-level ground truth.
5. **Explicit glyph feature fusion (F versus E):** -0.17 percentage points TextVQA (image-cluster CI95 [-0.62, +0.28]; Holm p=1); OCR capped CER difference +0.0009. Result: inconclusive at the predeclared threshold.
6. **Regular cross-attention versus residual addition (G versus F):** +0.17 percentage points TextVQA (image-cluster CI95 [-0.36, +0.75]; Holm p=1); OCR capped CER difference -0.0065. Result: inconclusive at the predeclared threshold.
7. **Grouped deformable versus regular attention (H versus G):** -0.03 percentage points TextVQA (image-cluster CI95 [-0.60, +0.54]; Holm p=1); OCR capped CER difference -0.0031. Result: inconclusive at the predeclared threshold.
8. **Learned versus fixed zero offsets (H versus H0):** -0.06 percentage points TextVQA (image-cluster CI95 [-0.67, +0.55]; Holm p=1); OCR capped CER difference +0.0000. Result: inconclusive at the predeclared threshold.
9. **Spatial and context questions:** Deterministic disjoint keyword groups and their sample counts appear in `spatial_subgroups.csv` and `spatial_group_rules.json`. These are descriptive and underpowered for a causal claim.
10. **OCR to TextVQA transfer:** The pairwise lines above give both OCR capped CER and TextVQA effects on separate locked evaluation sets. A negative CER difference with a nonpositive or inconclusive TextVQA difference is an OCR gain without demonstrated answer transfer.
11. **Parameter count and latency:** The table below separates training and actual inference parameters. Latency is median seconds per question; A-best and raw came from the earlier Notebook 09 session.

| Arm | Trainable training parameters | Inference parameters | Median VQA latency (s) |
|---|---:|---:|---:|
| a800 | 12900353 | 12900353 | 0.952 |
| b800 | 12967170 | 12900353 | 0.942 |
| c800 | 12967170 | 12967170 | 0.942 |
| d800 | 12967170 | 12967170 | 0.942 |
| e0800 | 13485664 | 12900353 | 0.943 |
| e800 | 13485664 | 12900353 | 0.942 |
| f800 | 14536288 | 14536288 | 0.942 |
| g800 | 15586912 | 15586912 | 0.943 |
| h800 | 15605352 | 15605352 | 0.944 |
| h0800 | 15586912 | 15586912 | 0.944 |

12. **Combining with Notebook 10 or 11:** This experiment trains and evaluates each component independently. A combined system has not been trained, so compatibility and added value remain hypotheses.
13. **Unverified hypotheses:** Accurate character localization from word boxes, transfer beyond this fixed retrospective cohort and seed, stability under different blur severities, and benefit from combining with Notebook 10/11 are untested. Attention maps and sampling points show model mechanics, not causal explanations.


## Interpretation and limits

Training-only coefficients: {'lambda_binary': 0.0017068576307120412, 'lambda_glyph': 0.0013811850258539857}. Synthetic glyph targets use DejaVu Sans, with 256 audited training crops. They are approximate per-word renderings, not character-position ground truth.
The word polygon mask uses strong positive supervision and weak uncertain exterior negatives. Mask precision and false positives are annotation-relative. E0 isolates binary versus class-aware synthetic glyph supervision; H0 isolates learned offsets against a fixed-offset deformable control.
The previously viewed TextVQA cohort and one training seed limit generalization. Branches have different parameter counts. OCR gains alone do not establish transfer to VQA. Confidence intervals including zero do not establish equivalence. Raw and A-best latency come from Notebook 09 and are not same-session comparisons. No RGB restoration or external OCR is used at inference.

Numerical recovery: the original training job failed at D after 38 updates from an AMP nonfinite gradient. B/C were already complete. D restarted from its step-0 full checkpoint; the recovery script retries nonfinite AMP steps at a lower loss scale without advancing the optimizer step or sample index. See `recovery_audit.md` and `training_recovery_events.jsonl`. This intervention was made after observing the training failure.
Spatial/question-type groups are assigned by frozen question-text keywords only; see `spatial_subgroups.csv`. They are small descriptive subgroups and cannot isolate a causal spatial-reasoning effect.
Predetermined galleries: `qualitative_gallery/holdout_predictions/index.html` shows blurred OCR holdout crops, word/glyph targets, predictions, attention for a central query, and deformable sampling points. `qualitative_gallery/vqa_fixed/index.html` shows the first 12 locked question IDs, full image and ROI, all answers and soft scores. The two galleries use separate cohorts; sampling and attention images are descriptive.
Primary comparisons with a positive image-cluster CI and Holm p<0.05: none.