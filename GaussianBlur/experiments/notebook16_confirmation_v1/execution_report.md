# Notebook 16 supplementary validation ? execution audit

## Locked data

- TextVQA val: 5,000 questions / 3,166 images.
- Conservative scan of 584 existing `/predictions/` and `/results/` JSON, JSONL, CSV files found 2,523 val images referenced in inference-like artifacts. Some references may only be input indexes, so this count may overexclude.
- The 643 remaining images with files were locked before any new ROI/inference, one lowest question ID per image, in `cohort_manifest.json`. This cohort is absent from the scanned inference-like artifacts. It is **not certified globally unseen** because previous Kaggle/manual exposure cannot be reconstructed and some image IDs appeared in metadata enumeration.
- A 1,000-image cohort meeting this conservative local criterion is impossible with the available 3,166-image val split. No previously seen images were added to inflate the count.
- An image-content control manifest was locked separately: 40 cases where F improved over B, 40 worsened, 40 changed answer without score change, and 80 unchanged; donor image mapping is deterministic. Its selection uses historical outcomes, so its inference is diagnostic, not confirmation.

## Implementation and checks

- New files are confined to `notebook16_confirmation_v1/` inside Danh; NB16 source, checkpoints and previous predictions are unchanged.
- ROI generator uses the existing NB16 `roi_gen.py`, frozen Qwen grounding prompt, blur radius 2, FP32 vision/FP16 LM, and 20% bbox expansion. `roi_manifest.json` will record prompt, source hash, model path, preprocessing, question-to-image joins, dimensions, and fallback counts. All boxes are checked against actual image sizes. Existing NB16 expansion was reproduced exactly on 25 historical entries.
- Confirmation inference reuses NB16 BF16 evaluation loader, frozen checkpoint and step-800 adapters. It asserts 643 unique question/image IDs, disjointness from NB16 train/dev and historical eval, equal token counts across six arms, and all predictions present before analysis.
- Image controls replace both global and ROI inputs with either flat gray at the same dimensions or a different historical image/ROI; question and model remain fixed. Neither control is a valid TextVQA question-image pair, so retained GT match is only descriptive.
- Python compilation and CLI parsing passed for the new scripts. The new GPU paths have not run as of this report.

## Scheduler

- ROI grounding: Slurm **221768**, accepted without a dependency; pending account job limit at submission.
- Image-content controls: Slurm **221790**, accepted without a dependency; pending account job limit at submission.
- The ROI job now submits the three 643-question evaluation groups itself **only after** creating and validating the ROI manifest. It uses absolute `sbatch`, no dependencies, and records each job ID atomically in `audit/evaluation_jobs.json`. The final completed evaluation group or image-control job invokes `maybe_analyze.py`; it checks exact row counts for all six confirmation and twelve control files before running CPU analysis under a file lock. If anything is incomplete, no final statistics are produced.

## Additional static checks

- All 643 cohort image files opened and matched their annotation width/height. There are zero image-ID overlaps with NB16 train/dev or its 1,000-question historical evaluation.
- The new Python modules compile and import; `maybe_analyze.py` correctly reports waiting before GPU outputs exist. These do not substitute for allocated-GPU execution.
