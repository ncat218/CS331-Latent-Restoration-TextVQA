# Notebook 14 final report

All values below are retrospective diagnostics on the locked 1000-question cohort. Clean-image arms are ORACLE references, not deployable methods.

| Arm | Global | ROI | Soft accuracy |
|---|---|---|---:|
| O00 | blur | blur | 68.02% |
| R1 | blur | NB06 enhanced blur | 69.20% |
| O01 | blur | clean oracle | 72.96% |
| O10 | clean oracle | blur | 79.59% |
| O11 | clean oracle | clean oracle | 78.79% |

## Primary paired comparisons

- R1_minus_O00: +1.18 pp, image-cluster CI95 [+0.04, +2.35] pp; Holm p=0.0484; improved/worsened/unchanged 36/22/942.
- O01_minus_O00: +4.94 pp, image-cluster CI95 [+3.26, +6.66] pp; Holm p=0.0007; improved/worsened/unchanged 82/24/894.
- O10_minus_O00: +11.57 pp, image-cluster CI95 [+9.13, +14.01] pp; Holm p=0.0007; improved/worsened/unchanged 182/51/767.
- O11_minus_O00: +10.77 pp, image-cluster CI95 [+8.29, +13.33] pp; Holm p=0.0007; improved/worsened/unchanged 180/59/761.
- O01_minus_R1: +3.76 pp, image-cluster CI95 [+1.97, +5.61] pp; Holm p=0.0007; improved/worsened/unchanged 81/39/880.
- O01_minus_O10: -6.63 pp, image-cluster CI95 [-8.92, -4.41] pp; Holm p=0.0007; improved/worsened/unchanged 54/129/817.
- interaction: -5.74 pp, image-cluster CI95 [-7.67, -3.82] pp; Holm p=0.0007; improved/worsened/unchanged 30/96/874.

## Recovery and failures
- Recovery efficiency: 0.2388663967611336. ratio of accuracy gaps, not percent recovered information
- Clean ROI rescues but Enhancer misses: 67; raw fully correct but Enhancer worsens: 14. These groups overlap where definitions allow.
- ROI annotations available with words for 984/1000 QA; mean annotated text area retained 0.343. This does not establish answer relevance.
- General OCR capped CER raw/R1/clean: 0.6694/0.6184/0.4131; these 200 crops are separate from VQA QA.

## Feature-space diagnostic (200 fixed QA)

- improved (n=8): residual ratio 0.4776076525449753, clean-direction alignment 0.014539924144628458, enhanced-to-clean relative L2 0.9480898231267929. Descriptive, not causal.
- worsened (n=3): residual ratio 0.4933411081631978, clean-direction alignment 0.023024989757686853, enhanced-to-clean relative L2 1.2260965903600056. Descriptive, not causal.
- unchanged (n=189): residual ratio 0.4893960985872481, clean-direction alignment 0.013578355059806238, enhanced-to-clean relative L2 1.0677803064149523. Descriptive, not causal.

## Hypothesis decisions

- H1: Inconclusive. See factorial, feature and ROI artifacts; unsupported causal attribution remains open.
- H2: Partially supported. See factorial, feature and ROI artifacts; unsupported causal attribution remains open.
- H3: Not tested due to feasibility. See factorial, feature and ROI artifacts; unsupported causal attribution remains open.
- H4: Partially supported. See factorial, feature and ROI artifacts; unsupported causal attribution remains open.
- H5: Not tested due to feasibility. See factorial, feature and ROI artifacts; unsupported causal attribution remains open.
- H6: Not tested due to feasibility. See factorial, feature and ROI artifacts; unsupported causal attribution remains open.
- H7: Inconclusive. See factorial, feature and ROI artifacts; unsupported causal attribution remains open.
- H8: Not tested due to feasibility. See factorial, feature and ROI artifacts; unsupported causal attribution remains open.
- H9: Inconclusive. See factorial, feature and ROI artifacts; unsupported causal attribution remains open.

## Skipped or conditional diagnostics

Answer-region replacement, oracle ROI, answer-specific OCR, verified transcript oracle and residual token masking were skipped: no human-verified answer-region locations or transcripts were available. Layer-wise probing and extra interpolation were deferred to keep priority-0 inference complete. No AI labels were treated as ground truth.

## Next experiment

Use human-verified answer-region labels on a preselected subset before testing oracle ROI or answer-relevant OCR. If factorial evidence points to a stable global or ROI gap, test that specific bottleneck with a new independent cohort and seed. This report does not propose a new architecture.
