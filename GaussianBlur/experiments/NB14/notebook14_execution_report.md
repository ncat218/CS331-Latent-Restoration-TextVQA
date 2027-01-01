# Notebook 14 execution report

- Job ID: `211053` (`nb14-oracle`). Submitted through Slurm `sbatch`; initially pending with `AssocGrpJobsLimit` while Notebook 13b is running.
- Request: one H200 `gpu:2g.35gb:1` MIG slice, 8 CPUs, 64 GB RAM, 16 hours, normal partition, `mig2-35` QoS.
- Command: `squeue -j 211053 -o "%i %j %t %M %R"` after `module load slurm/slurm/25.05`.
- Logs: `logs/nb14-oracle-211053.out` and `.err` after job starts.
- Order: CPU preflight; Qwen load; 20 processor-grid checks; 1,000 QA x five arms (O00, R1, O01, O10, O11); per-question token parity; 200-question frozen feature diagnostics; 200-crop x three-arm general OCR; CPU image-cluster bootstrap, ROI coverage, transitions, failure candidates and final report.
- Resuming: rerun the same Slurm script only if the first job stopped. JSONL pairs with matching run hash are reused. A changed script/input invalidates `configs/run_lock.json` and requires a new experiment, not silent resume.
- Annotation-dependent answer-region replacement, oracle ROI, verified transcript oracle, answer-specific OCR and residual mask are skipped because no human-verified answer locations are available. Layer-wise probing and extra interpolation are deferred.
- GPU checks and outcome figures are pending at submission time. CPU preflight and syntax checks passed. Existing Notebook 00-13 artifacts and checkpoints were not modified.

## Recovery on 2026-11-30

First job 211053 and retry 215856 failed when the Danh user quota was exhausted; scheduler exit code 1. An identical duplicate of the first O00 prediction from the two attempts was deduplicated after matching arm, question ID, image ID, answer, token counts, input hash and run hash. The duplicate upload archive `plugnet_notebook08_h200/nb08_upload.tar.gz` was removed after verifying extracted source and input copies; the interrupted `plugnet_notebook13b_h200/checkpoints/control/best.pt.tmp` was removed. This freed 339,924,259 bytes. A 256 MiB write and fsync test succeeded. Job 215888 hit the duplicate assertion before inference and was not reused. Current job 215909 is running; at 1 minute 53 seconds it had written 95 prediction rows. Run hash remains unchanged.
