# Data leakage audit

- Locked TextVQA train manifest: 1,200 unique question IDs and 1,200 unique image IDs.
- Image-disjoint split with seed 1616: 1,100 train and 100 internal dev.
- Historical evaluation: 1,000 unique questions/images, no train/dev overlap by question or image ID.
- Every train/dev question ID matches its ROI geometry image ID; 1,185 real ROIs and 15 full-image fallback. Evaluation has 20 full-image fallback.
- All 1,200 samples preserve ten official answer annotations. The locked target equals `src.joint07.choose_answer(answers)` for every sample: largest normalized answer group, then deterministic lexical representative.
- The target and order are identical in both LoRA arms. Evaluation answers are used only after generation to score predictions.
- Historical cohort was examined in earlier notebooks and is not independent confirmation.
- Manifest SHA256: `5b36c15df8abfc01369dd56ac01b10888938793adb101fe5195ed9396aa201a3`; ROI SHA256: `d958bbcda3a4d3e2a6a2875205e0b72d0edc512e5a14698467168b0808b6f26b`; eval SHA256: `04e2e6500a7dae826377bcb1a4797cd08981a1fe13a6a50dc4322ae0dce1bfb0`.

## Prior NB06 OCR exposure

The frozen NB06 Enhancer was pretrained on OCR crops from 19,354 TextOCR train images. That pool overlaps 1,081/1,100 LoRA train images and 99/100 LoRA internal-dev images, but 0/1,000 historical evaluation images. This is expected transfer learning, yet the internal dev set is image-disjoint only with respect to LoRA training, not unseen by the pretrained Enhancer. The 150 NB06 OCR holdout images overlap neither VQA train/dev nor historical evaluation.
