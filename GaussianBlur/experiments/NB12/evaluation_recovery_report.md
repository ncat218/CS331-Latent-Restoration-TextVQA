# Notebook 12 evaluation recovery ? 29 Nov 2026

Training job 205705 completed all branches, including h0 at 800/800 updates. Evaluation job 205706 failed before inference at `eval12.py:89` because `b800` was parsed with `arm[:-4]`, yielding an empty branch name; the same incorrect slice appeared in `branch_for`.

The original `eval12.py` was copied to `eval12.py.before_branch_parse_fix_20261129`. Both 800-suffix parsers were corrected to `arm[:-3]`; `_best` parsing remains `arm[:-5]`. AST syntax validation passed for `eval12.py`, `evaluate_targets12.py`, and `postprocess12.py`. All 18 branch/checkpoint paths were checked. No training source or checkpoint was modified.

Resubmitted only `eval12.slurm` as Slurm job **207031**. Scheduler accepted it and reported `R` on `h200node01`. The job successfully passed the old checkpoint assertion, loaded frozen Qwen on a 34.9 GB MIG slice, and began writing `work/textvqa_predictions.jsonl`. The Slurm script runs evaluation, target diagnostics, and CPU postprocessing sequentially. Prediction files are resumable. This is an in-progress recovery; `work/final_report.md` will be generated only after the job completes.

Log: `logs/nb12-cam-eval-207031.out` and `.err`. Checkpoints: `work/checkpoints/`. Results: `work/`.
