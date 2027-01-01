# Notebook 15 ? ROI contribution and crop geometry

Historical 1,000-question radius-2 cohort. Frozen Qwen and frozen NB06 Enhancer. Fixed letterbox geometry gives exact 576 or 288 merged image tokens; this preprocessing differs from Notebook 01 and 14. Clean arms are oracle diagnostics.

| Arm | Soft accuracy | Image tokens |
|---|---:|---|
| B1 | 63.42% | 576 |
| B2 | 76.32% | 576 |
| B3 | 42.36% | 576 |
| B4 | 42.87% | 576 |
| B5 | 53.21% | 576 |
| B6 | 63.78% | 288+288 |
| B7 | 65.18% | 288+288 |
| B8 | 69.96% | 288+288 |
| B9 | 71.26% | 288+288 |
| B10 | 72.92% | 288+288 |
| B11 | 61.95% | 288 |
| B12 | 43.85% | 288 |
| B13 | 70.14% | 288 |
| B14 | 44.54% | 288 |
| C35_ROI | 44.47% | 288 |
| C50_ROI | 48.14% | 288 |
| C35_FUSION | 64.44% | 288+288 |
| C50_FUSION | 64.30% | 288+288 |

## Nine locked paired comparisons

- B12_minus_B11: -18.10 pp, image-cluster CI95 [-21.17, -15.05], Holm p=0.0009; win/loss/tie 80/271/649.
- B6_minus_B11: +1.83 pp, image-cluster CI95 [+0.01, +3.65], Holm p=0.2250; win/loss/tie 68/48/884.
- B6_minus_B12: +19.93 pp, image-cluster CI95 [+17.15, +22.80], Holm p=0.0009; win/loss/tie 262/52/686.
- B14_minus_B12: +0.69 pp, image-cluster CI95 [-0.87, +2.32], Holm p=1.0000; win/loss/tie 47/41/912.
- B14_minus_B3: +2.18 pp, image-cluster CI95 [+0.23, +4.14], Holm p=0.1824; win/loss/tie 78/53/869.
- C35_roi_minus_C20_roi: +0.62 pp, image-cluster CI95 [-1.11, +2.38], Holm p=1.0000; win/loss/tie 53/50/897.
- C50_roi_minus_C20_roi: +4.29 pp, image-cluster CI95 [+2.27, +6.36], Holm p=0.0009; win/loss/tie 86/44/870.
- C35_fusion_minus_C20_fusion: +0.66 pp, image-cluster CI95 [-0.38, +1.73], Holm p=0.9111; win/loss/tie 25/18/957.
- C50_fusion_minus_C20_fusion: +0.52 pp, image-cluster CI95 [-0.74, +1.79], Holm p=1.0000; win/loss/tie 30/26/944.

## Direct answers

1. Same-budget global blur 288 B11 61.95%, ROI blur 288 B12 43.85%; judge difference with B12_minus_B11 CI above.
2. ROI-only blur reaches 43.85% at 288 and 42.36% at 576 tokens; clean ROI-only oracle 53.21%.
3. Blur fusion B6 63.78%; compare to both same-budget branches using the two fusion contrasts above. Adding ROI changes the inherited prompt by adding the ROI hint, so the image contribution is not isolated perfectly.
4. ROI-only enhanced B14 44.54% vs ROI-only blur B12 43.85%; B4 at 576 reaches 42.87%.
5. Fusion enhanced B7 65.18% vs fusion raw B6 63.78%. Compare this descriptive gain with the ROI-only locked contrast; interaction is exploratory.
6. Crop 20/35/50 ROI-only: 43.85%/44.47%/48.14%; fusion: 63.78%/64.44%/64.30%. Use paired CIs, not rank alone.
7. TextOCR annotation-relative area retained at 20/35/50: 0.343/0.368/0.389. This measures text coverage, not correct answer evidence; larger crop also changes text scale after resizing.
8?9. Keyword question groups are in `metrics/question_type_heuristics.json`. They are overlapping heuristic candidates, not verified question types; full paired question IDs are in `metrics/paired_question_ids.json`.
10. Matched-fusion remaining clean-ROI gap B8?B7: +4.78 pp (descriptive oracle gap).
11?12. Direction for Notebook 16 should follow the locked paired CIs and a new independent cohort. This historical diagnostic cannot alone justify a new architecture.

## Quality and limits

All 18 arms have 1,000 predictions; 980 real ROIs and 20 full-image fallbacks were retained. Fallback subgroup results are separate in `metrics/fallback_subgroups.json`. Qwen weights were sampled unchanged; trainable parameters were zero. No answer, OCR transcript or annotation entered inference. The inherited single-image and fusion prompts differ by a fixed ROI hint. Gray letterbox may affect accuracy and is not the old pipeline. No human-verified answer-region labels exist; character clipping statistics are annotation-relative only. Repeated historical evaluation and one checkpoint limit generalization.
