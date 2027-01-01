# Experiment index

This index preserves separate source versions. Config, checkpoint, split, environment and result files must be read together. Directory links are intentional when a study contains several arms. Results not verified complete are not presented as successes.

| Experiment | Source | Config/result evidence |
|---|---|---|
| A0, Oracle S0 | [LR4/src/snapshots/Q-LRG-Robust-Scene-Text-VQA](LR4/src/snapshots/Q-LRG-Robust-Scene-Text-VQA) | [LR4/results/oracle_S0](LR4/results/oracle_S0) |
| S1a/S1b, A1/A2 and clean-only controls | [LR4/src/snapshots/Q-LRG-Robust-Scene-Text-VQA](LR4/src/snapshots/Q-LRG-Robust-Scene-Text-VQA) | [LR4/experiments/s1_11305](LR4/experiments/s1_11305) |
| Official full-image evaluation / Pre-Merger | [LR4/src/snapshots/final-tooling-xszFH1L0](LR4/src/snapshots/final-tooling-xszFH1L0) | [LR4/results/official_52963](LR4/results/official_52963) |
| Pre-Merger training | [LR4/experiments/pre_48633](LR4/experiments/pre_48633) | [LR4/experiments/pre_48633](LR4/experiments/pre_48633) |
| Fair/native crop fusion | [LR4/src/snapshots/qlrg-s1-crop-81bcfd0](LR4/src/snapshots/qlrg-s1-crop-81bcfd0) | [LR4/results/fusion_68268](LR4/results/fusion_68268) |
| Checkpoint matrix incl. crop restorers | [LR4/src/snapshots/qlrg-checkpoint-matrix-3ca5992](LR4/src/snapshots/qlrg-checkpoint-matrix-3ca5992) | [LR4/results/checkpoint_matrix_112448](LR4/results/checkpoint_matrix_112448) |
| VR/SR, SwinIR controls | [LR4/src/snapshots/qlrg-restore2](LR4/src/snapshots/qlrg-restore2) | [LR4/results/vr_sr_166502](LR4/results/vr_sr_166502) |
| Cross-degradation 6,400-image study | [LR4/src/snapshots/qlrg-crossdeg](LR4/src/snapshots/qlrg-crossdeg) | [LR4/src/snapshots/qlrg-crossdeg](LR4/src/snapshots/qlrg-crossdeg) |
| T01/T03/T05/T06 course supplements | [LR4/experiments/post_report/completion-bench-v1](LR4/experiments/post_report/completion-bench-v1) | [LR4/results/post_report/T01_T06](LR4/results/post_report/T01_T06) |
| T04 loss ablation | [LR4/experiments/post_report/completion-bench-v1](LR4/experiments/post_report/completion-bench-v1) | [LR4/results/post_report/T04_recovery_audit](LR4/results/post_report/T04_recovery_audit) |
| T02 full+crop end-to-end cost recovery | [LR4/experiments/post_report/fusion-cost-recovery-v1](LR4/experiments/post_report/fusion-cost-recovery-v1) | [LR4/experiments/post_report/fusion-cost-recovery-v1](LR4/experiments/post_report/fusion-cost-recovery-v1) |
| NB00–NB07 training/baseline/OCR/ablation | [GaussianBlur/src/snapshots/kaggle_NB00_NB07](GaussianBlur/src/snapshots/kaggle_NB00_NB07) | [GaussianBlur/results/historical](GaussianBlur/results/historical) |
| NB14 no-PSU VQA diagnosis | [GaussianBlur/experiments/NB14/source](GaussianBlur/experiments/NB14/source) | [GaussianBlur/experiments/NB14/results](GaussianBlur/experiments/NB14/results) |
| NB15 global/ROI | [GaussianBlur/experiments/notebook15_roi_global_diagnosis](GaussianBlur/experiments/notebook15_roi_global_diagnosis) | [GaussianBlur/experiments/notebook15_roi_global_diagnosis](GaussianBlur/experiments/notebook15_roi_global_diagnosis) |
| B1/B2 cross-degradation | [GaussianBlur/experiments/notebook18b_blur_vs_lr4](GaussianBlur/experiments/notebook18b_blur_vs_lr4) | [GaussianBlur/experiments/notebook18b_blur_vs_lr4](GaussianBlur/experiments/notebook18b_blur_vs_lr4) |
| D01 · Raw vs NB06 cost, job 534052 | [benchmark](GaussianBlur/results/post_report/D01_534052/benchmark_v2.py) | [results](GaussianBlur/results/post_report/D01_534052/report.md) |
| D01 failed initial attempt | [GaussianBlur/results/post_report/D01_522775](GaussianBlur/results/post_report/D01_522775) | [GaussianBlur/results/post_report/D01_522775](GaussianBlur/results/post_report/D01_522775) |
| Shared HTTP demo | [demo/historical](demo/historical) | [demo/results](demo/results) |

## Artifact-level records

ARTIFACT_INDEX.csv lists every exported run/config/summary/result/guard/training JSON, report CSV and checkpoint metadata path. CHECKPOINT_MANIFEST.md links known primary weights. SOURCE_HASH_AUDIT.json maps recorded source checksums to exported files. FILE_INVENTORY.csv includes SHA-256 for all exported files. These are the detailed provenance records behind the directory-level table.

## Incomplete provenance

11305 does not contain a full source snapshot identifier in run.json; checkpoint-compatible core source and its recipe are preserved, but full launch-time checkout identity is unverified. Missing own-weight public download links and unresolved hashes are explicit. D01 job 534052 supersedes failed job 522775 for cost. D02 has no verified complete artifact. Original notebook outputs were removed for size/privacy; measured reports remain. Do not conflate later supplements with the original report tables.
