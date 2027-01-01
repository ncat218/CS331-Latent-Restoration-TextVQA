# Notebook 07 — Joint OCR and VQA supervision

PSU policy: drop; reference source: completed_notebook06. Notebook 06 TextVQA delta -0.0041, recognition CER delta -0.0072.
Reference: no_psu step 300, SHA-256 `57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54`. Both branches start from the same Enhancer state `4f3f60efe5e4426cd04cac12a05cbf1cfb8543b1f54cdbecbbf2e340c4a18952`.
Both branches completed 300 optimizer updates. Branch A: 8 OCR samples/update. Branch B: 4 OCR + 4 VQA samples/update.
One seed. Comparison is matched on updates and total samples, but differs in OCR exposure and compute. Evaluation cohort was viewed earlier.

## Main paired TextVQA comparison
Joint minus OCR-only: -0.04 pp; image-cluster bootstrap CI95 [-1.38, +1.31] pp.
Joint minus original checkpoint: -0.59 pp; CI95 [-2.00, +0.85] pp.
Joint minus blurred baseline: +0.65 pp; CI95 [-0.92, +2.27] pp.
Improved/worsened/unchanged: 41/33/926.

## Recognition
- raw: capped macro CER 0.6731, corpus CER 0.9434, word accuracy 0.2723.
- reference: capped macro CER 0.6281, corpus CER 0.6721, word accuracy 0.2723.
- ocr_only: capped macro CER 0.6246, corpus CER 0.7722, word accuracy 0.2788.
- joint: capped macro CER 0.6312, corpus CER 0.7251, word accuracy 0.2762.
Joint minus OCR-only capped macro CER: +0.0065; paired CI95 [-0.0050, +0.0181].
Initial OCR/VQA gradient cosine on locked probe: +0.050; one diagnostic pair does not establish a training-wide conflict rate.
Measured training time: OCR-only 0.19 h; joint 0.75 h. OCR presentations: 2,400 versus 1,200; joint VQA presentations: 1,200.
The only trainable inference module is the same Enhancer; PSU is not invoked and the architecture/token budget are unchanged. Per-configuration inference latency is in textvqa_metrics.csv.

## Interpretation
A positive paired delta whose CI excludes zero supports joint supervision on this retrospective cohort. Otherwise report a trend or negative result without a superiority claim.
OCR retention must be judged from the paired recognition scores; a TextVQA gain alone does not establish better reading.
PSU is training-only. Inference architecture is identical across enhanced configurations.
Do not select joint supervision as final based on this run; the paired VQA or recognition evidence is insufficient.
