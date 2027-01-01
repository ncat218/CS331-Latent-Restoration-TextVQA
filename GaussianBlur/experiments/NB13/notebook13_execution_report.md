# Notebook 13 ? GPU execution report

Updated: 29 Nov 2026, Asia/Saigon. **Job 206678 accepted and running** on `h200node01` at the last check. This is a status report; model results are pending.

## Approved design
The user removed Cell Pointer, localization loss and the 250 candidate labels. Notebook 13 contains only A (unchanged NB06 step-300 no-PSU baseline), B (question-conditioned FiLM), and C (exact-parameter-matched image-conditioned control). The ROI source is frozen Qwen grounding fallback, not Vision-RL?. Original Qwen vision/LLM and NB06 Enhancer weights are frozen. B/C each train exactly 2,102,272 FiLM-generator parameters. FiLM is applied to the 512-channel Enhancer hidden representation before its existing local conv and capped residual; no token geometry/count changes.

B pools frozen Qwen **question-only input embeddings**. C pools ROI post-merger features and uses the same normalization/affine generator, giving a strong question-blind control. Qwen language hidden states are not used; no extra full LLM forward is added for conditioning.

OCR-only crops contain no question. To train a question effect, the objective uses the already tested NB07 joint setup, `0.5 OCR CE + 0.5 VQA CE`, four OCR plus four VQA microbatches/update. NB07's joint result was not positive evidence; this choice supplies question-dependent gradient, not an expected gain. B/C have 800 updates each, same sample order, seed 1313, AdamW LR 1e-4, weight decay 0.01 and 50-step warmup. Baseline A is never trained. Best is selected by held-out VQA teacher-forced CE on 100 training-split questions; the 1,000-question retrospective cohort is not used for checkpoint selection.

## Checks completed before submission
- All new Python scripts passed AST syntax validation; Slurm script passed `bash -n`; notebook JSON has 13 cells.
- CPU preflight verified NB06 checkpoint SHA-256 `57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54`, step 300, no PSU; 1,100 VQA train, 100 validation, 1,000 retrospective evaluation; zero train/evaluation image overlap and zero continuation train/validation image overlap. OCR continuation pool excludes validation images. Run hash: `0e80d41689b901a328502992de944f063a2a633ae8c8471f5ab088a395c0a3ae`.
- B/C have identical parameter counts and exactly reproduce NB06 output at zero initialization on a CPU tensor check (`max_abs_identity_diff=0`). Synthetic gradient checks showed nonzero affine gradients and no base-Enhancer gradient. Actual GPU question/feature/gradient/Qwen-frozen checks are embedded in `train13.py` and have not yet completed.
- Slurm node inventory offers H200 resources. At job start `nvidia-smi` reported NVIDIA H200, 143771 MiB visible total and 39163 MiB used. This reports visible device memory; the requested Slurm resource is `gpu:2g.35gb:1`. Login node RAM was about 62 GiB with 57 GiB available, shared NFS showed 74 TiB free. Per-user storage quota was not verified.

## Scheduler and artifacts
- Command: `sbatch /datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook13_h200/nb13.slurm`
- Accepted active job: **206678**. Slurm reported state `R` on `h200node01` at the last check.
- Log: `logs/nb13-film-206678.out`, `logs/nb13-film-206678.err`.
- Checkpoints: `checkpoints/film/{last,best,step_*.pt}` and `checkpoints/control/{last,best,step_*.pt}`.
- Results: `results/`; notebook: `13_question_conditioned_film.ipynb`; locked configuration: `configs/experiment.json`, `configs/split.json`, `configs/run_lock.json`.
- Training, evaluation and postprocessing run sequentially in **one** Slurm job. Atomic last checkpoints and hash checks support restart after interruption; results JSONL are resumable. If a branch fails, previously completed branch artifacts remain.

An initial submission, job **206677**, failed after one second before training because the Slurm script's `nvidia-smi --format` option was accidentally truncated during line-ending repair. The script was corrected and resubmitted once as 206678. No old artifact was modified.

## Pending
Full training, validation-selected steps, same-session A/B/C evaluation, paired bootstrap, OCR retention, question-shuffle diagnostic, latency and peak GPU memory are not yet available. The 1,000-question evaluation cohort was viewed in earlier notebooks, so any result remains retrospective. The NB06 checkpoint may have prior OCR exposure to images in the 100-question VQA validation subset; only VQA answer supervision is held out for this continuation.

## Runtime check after submission
At approximately step 10 of FiLM training, job 206678 was still `R` on `h200node01`. Inside the allocated GPU, PyTorch reported 34.897 GB total and 25.351 GB free after loading frozen Qwen (8.847 GB allocated). Early-step peak allocated memory was 14.342 GB. The FiLM condition check at step 10 found distinct question affine outputs (`max_abs_diff=0.0240587`) and a nonzero change to actual ROI features relative to the frozen NB06 Enhancer (`max_abs_change=0.125294`). Adapter gradient was finite/nonzero; the base Enhancer remained frozen. Training logs record residual ratio and per-token cap saturation. These checks establish functioning conditioning, not an efficacy result.
