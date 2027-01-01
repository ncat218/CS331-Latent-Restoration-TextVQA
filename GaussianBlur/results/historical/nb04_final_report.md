# Notebook 04 — Final experiment report

## Data audit

Original Notebook 03: 1,000 paired questions; 31 improved and 23 worsened soft scores recomputed from ground-truth answers. The original result is unchanged: C 66.44%, D 67.33%, D−C +0.89 pp, question-bootstrap CI95 [-0.26,+2.09] pp.

Independent cohort: 1000 questions on 1000 images, one question per image, disjoint from original cohort, 02b train/holdout and Notebook 03 independent recognition images. Cohort seed 1338; lock SHA256 `62325db8fb53cdb595830e0a4178d77a232795d04b6c49745eb00f34645fb879`; manifest hash `a0706a38269922c84e0b47cf0b41098a92401f4a81421f52dc511d98276b314c`. Selected before ROI grounding and model predictions.

## Independent TextVQA

C 68.27%, D 68.85%, D−C +0.58 pp. Image-cluster bootstrap CI95 [-0.65,+1.78] pp. Improved/worsened/unchanged: 32/26/942. Changed predictions: 285; changed scores: 58. Point estimate is positive, but image-cluster CI includes zero; replication remains uncertain.

## Error mechanism

The 54 original score-changing cases have actual images, blurred ROI and feature-change maps in `qualitative_gallery.html`. The map is not an enhanced RGB image. Category counts currently: {'uncertain': 54}. Category by score direction: {'uncertain': {'improved': 31, 'worsened': 23}}. Preliminary review: 0/54 cases have two reviewer labels; agreement not reported as complete. Do not interpret `uncertain` as a mechanism. Blind transcription sheet: `blind_review_manifest.csv`.

Notebook 03 independent recognition: capped macro CER raw 0.6713 vs enhanced 0.6144; word accuracy raw 0.2631 vs enhanced 0.2759. Paired CER difference CI95 [-0.0867,-0.0293]. This is a separate sample from TextVQA; it cannot establish per-question CER-to-VQA correlation.

Mean residual-cap fraction on 31 improved vs 23 worsened original cases: 0.881 vs 0.927. This descriptive association does not establish causality or a limit on TextVQA.

Notebook 03 recognition improvement was measured on a different 200-image sample from TextVQA evaluation. Direct crop-level CER-to-VQA correlation is therefore unavailable; mechanism requires the visual case review.

## Research decision

Report the original and independent cohorts separately. The method has independent evidence of recognition enhancement. This is a viable thesis topic if framed as a measured study of text-aware enhancement and transfer limits; do not claim robust TextVQA gains unless both evaluation cohorts support them. The next research action is completing blinded review of score-changing cases; do not infer counts of OCR gain/loss before labels exist.
