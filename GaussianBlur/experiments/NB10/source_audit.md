# Notebook 10 source audit

## Historical reference

- Notebook 06 no-PSU `last.pt`: step 800; `best.pt`: step 300. Both use config hash `8f6e2cb52947fb61` and share the recorded initial Enhancer hash. The new training process reconstructs the Enhancer after loading the frozen Qwen and refuses to continue unless its state hash matches the historical hash.
- Training recipe is read from `src.train_llm`: `build_trainables` seeds Enhancer construction; `build_optimizer` uses AdamW and the original scheduler; `train_step` uses OCR teacher-forced CE with accumulation. PSU is omitted by passing `None` to optimizer and training calls.
- The original sample order is checked against all 800 rows of Notebook 06 training logs. Radius assignment uses an independent NumPy RNG.
- `src.train_data.TrainCropDataset.render(keep_full=True)` returns the original RGB image, crop coordinates and target words. Notebook 10 blurs that full image once, then crops and applies the existing ROI resizing. The radius-2 path is checked against the historical crop renderer.
- Qwen, blur, crop, enhancer, scoring and evaluation source files copied from Notebook 07 have byte hashes identical to the Notebook 09 evaluation source (verified on the server before submission).

## Execution checks

Already checked: Python syntax of all Notebook 10 scripts; notebook cell compilation and notebook format; referenced Notebook 06/09 input paths and checkpoint SHA; source hash match for the Notebook 09 inference implementation. The new project inputs are linked under `/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook10_h200` without altering earlier experiments.

Pending GPU run: exact reconstructed initialization hash; five-severity gradient gate; small-set learning probe and reset; 800 valid updates; checkpoint/manifest resume; paired evaluation and final statistics. These must be reported from actual run artifacts and cannot be inferred from static inspection.
