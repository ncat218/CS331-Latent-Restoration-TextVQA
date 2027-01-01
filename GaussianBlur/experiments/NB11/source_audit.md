# Notebook 11 source audit

Notebook 06 no-PSU historical reference: best step 300, last step 800, config hash `8f6e2cb52947fb61`, best checkpoint SHA-256 `57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54`. Its 800 sample-key batches and 150-crop holdout are read from preserved manifests/logs. A/B/C/D require the same pre-training Enhancer state hash `5b3da189a9dae37c104c519fc2b19de31b909ccd9f843899a56f20fc0a0c3c84`.

Existing `src.train_data` blurs the full original image before the contextual crop and applies `fit_roi_crop` to both clean and blur crops. `src.qwen_wrap.vision_features` returns post-merger row-major tokens; `EnhancedROIHook.last['enh']` holds the actual enhanced ROI tokens sent to the LLM. `src.train_llm.target_rows` supplies the exact causal prediction rows and target IDs. The historical CE uses `F.cross_entropy` on only those rows, including EOS.

CPU tests passed for exact token KL direction/identity/gradient, spatial masked cosine identity/empty-mask behavior, and synthetic polygon-to-grid mapping. The remote Notebook 11 project has immutable links to Notebook 06/09 artifacts under Danh. Its 12 real training-crop polygon-mask gallery passed a CPU preflight. Attention extraction and all training/evaluation claims remain pending GPU gates.
