# Notebook 11 — KD-LTR-inspired distillation on frozen Qwen

Four configurations share the Full Enhancer, radius-2 blur, OCR sample order, 800 updates and the verified initial state. A is historical Notebook 06 no-PSU. B adds token-level KD, C adds Qwen teacher-attention Visual Focus, and D adds TextOCR polygon Visual Focus. All Qwen parameters remain frozen.

| System | TextVQA | OCR capped CER | Median VQA latency (s) |
|---|---:|---:|---:|
| raw | 68.02% | 0.6693 | 0.94 |
| a800 | 68.99% | 0.6205 | 0.96 |
| b800 | 68.69% | 0.6305 | 0.94 |
| c800 | 68.60% | 0.6185 | 0.94 |
| d800 | 68.17% | 0.6152 | 0.94 |

## Paired findings

- b_minus_a: -0.30 pp, CI95 [-1.37, +0.78] pp; Holm-adjusted p=1.0000; improved/worsened/unchanged 21/26/953; OCR CER difference +0.0101.
- c_minus_b: -0.09 pp, CI95 [-0.81, +0.66] pp; Holm-adjusted p=1.0000; improved/worsened/unchanged 11/9/980; OCR CER difference -0.0121.
- d_minus_b: -0.52 pp, CI95 [-1.33, +0.26] pp; Holm-adjusted p=0.7831; improved/worsened/unchanged 10/15/975; OCR CER difference -0.0154.
- c_minus_d: +0.43 pp, CI95 [-0.21, +1.07] pp; Holm-adjusted p=0.7831; improved/worsened/unchanged 12/5/983; OCR CER difference +0.0033.

Selected attention rule: late; candidate diagnostics and eager/SDPA logit checks are in `attention_mask_validation.json`. Attention–polygon overlap is a localization diagnostic, not proof of correct reasoning.
Calibration weights: {'lambda_k': 1.3715057681229086, 'lambda_attention': 14.69662417918899, 'lambda_polygon': 14.69662417918899}; strategy `shared`. Weighted gradient ratios: {'kd_to_ce': 0.5, 'attention_to_ce': 0.3007066077940432, 'polygon_to_ce': 0.19929339220595685}. The teacher was never used as a replacement OCR label.

## Decision and limits

No new branch has established a positive TextVQA difference under the locked primary comparisons. Keep Notebook 06 as the reference pending independent confirmation.
The same fixed ROI and previously viewed 1,000-question cohort make this a retrospective enhancer comparison. One training seed cannot measure seed variation. OCR improvement alone does not establish VQA transfer. Confidence intervals containing zero do not establish equivalence. Raw and A-best latency rows came from Notebook 09 and are not a same-session latency benchmark against B/C/D. Auxiliary teacher, masks, and losses are absent at inference; trainable parameter count matches A. The original KD-LTR recognizer, attention mechanism, sequence distillation and loss coefficients were not reproduced.
