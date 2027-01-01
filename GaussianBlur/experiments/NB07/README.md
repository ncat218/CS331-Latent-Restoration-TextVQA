# Notebook 07 on H200

Project on server: `/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200`.

The generated [notebook](../../output/nb07_h200/07_joint_ocr_vqa_training_h200.ipynb) runs under `notebook07_h200.slurm` using the existing `plugnet_llm_reader_tf5` environment and one H200 MIG 2g.35gb allocation. The notebook keeps the Notebook 06 no-PSU checkpoint, source pins, 1,200 training questions, ROI generator/geometry audit, 300 updates per arm, losses, evaluation cohort and inference configuration. Files are written only under the new `Danh` run directory.

The Kaggle ROI cache was not available to the local Kaggle API (HTTP 401). The first H200 run regenerates all 1,200 ROIs and writes raw/failure caches, provenance, geometry manifest and a gallery before any training. A later Slurm rerun reuses only this server run's verified ROI cache. The trainer uses this run's `last.pt` only when the full run hash matches.

CPU preflight verified: Notebook 06 `no_psu/best.pt` SHA-256 `57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54`, step 300; 19,484 OCR train images; all 200 recognition images; all 1,000 evaluation images; 34,602 TextVQA train questions and 5,000 val questions.

Submitted Slurm job `193103` on 2026-11-28. It was observed running on `h200node02`, through the start of ROI generation. The earlier job `193102` failed before ROI/training because Windows path separators were emitted in the generated notebook; the generated notebook was corrected and resubmitted.

Monitor:

```bash
squeue -j 193103
tail -f /datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200/logs/nb07-h200-193103.out
```

Output root: `/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook07_h200/runs/run_20261128_h200_v1/work/nb07_no_psu_roi_v2`.
