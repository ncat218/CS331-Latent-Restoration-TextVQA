# Notebook 15 execution report

- Slurm job: `217748`, name `nb15-roi`.
- Request: one H200 `gpu:2g.35gb:1` MIG slice, 8 CPU, 64 GB RAM, 16-hour wall time, normal partition, `mig2-35` QoS.
- Status at first check: running; Qwen loaded with frozen vision FP32 and LM FP16, 8.847 GB allocated. All 18 arm files had begun receiving predictions. Representative output counts were exactly `[576]`, `[288]`, or `[288,288]` as registered.
- Logs: `logs/nb15-roi-217748.out` and `.err`.
- Output: `predictions/*.jsonl` then `metrics/`, `gallery/`, `figures/`, `final_report.md`.
- Resume: if interrupted, resubmit `nb15.slurm` unchanged; per-arm question IDs with matching run hash and image digest are skipped. Never run two copies concurrently. If code or input changes, create a new run with a new lock rather than reusing old predictions.
- Pending: all 1,000 QA per arm, paired bootstrap, crop-coverage analysis, gallery, final report. No GPU result or final conclusion is claimed yet.
