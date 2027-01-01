# Notebook 13b: implementation and execution audit

## Corrected comparison

B uses question-token embeddings to condition the FiLM generator. C uses mean ROI visual tokens with the identical frozen Enhancer, FiLM architecture, parameter count, training samples, optimizer, schedule and 800 updates. Every update sees eight VQA examples in both arms; OCR weight and OCR training sample count are zero. A is the unchanged Notebook 06 no-PSU step-300 checkpoint. The primary model comparison uses the fixed step-800 checkpoints, not the validation-selected best checkpoints.

This compares conditioning modalities, not only question semantics. B and C have different conditioning inputs, so any difference cannot be attributed solely to semantic alignment. The 1,000-question evaluation set is retrospective. One seed limits generalization.

## Checks performed before GPU submission

- Server preflight loaded Notebook 06 no-PSU step-300 checkpoint; SHA256 `57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54`.
- Verified 1,200 VQA ROI geometry entries and question/image mapping, 1,100 training and 100 image-disjoint validation questions, and zero image overlap with locked 1,000-question evaluation.
- Parsed all five Python scripts and 13 notebook cells. The notebook contains explicit `%run` magics and is not the job entrypoint.
- CPU identity check: FiLM and control outputs exactly equal the frozen Notebook 06 Enhancer output at initialization on synthetic feature tensors; each has 2,102,272 trainable parameters; gradients enter adapter parameters and not frozen base.
- Run hash `50a8a8f1a18081c1eb565eae3aea41f2778de03256be44db8cb231758ad4b565` covers experiment config, manifests, reference checkpoint, all copied source modules and experiment scripts. Resume is permitted only with this hash, arm, reference checkpoint hash, optimizer, scheduler, scaler and RNG state.
- Static review: no OCR training call, PSU loss or optimizer, or checkpoint from Notebook 13 in the training path. Qwen and base Enhancer parameters are frozen; gradient and weight checks run during GPU training.

## Pending GPU checks and outputs

The Slurm job runs Qwen-load, step-10 question/ROI conditioning, 800 updates per arm, fixed step-800 A/B/C evaluation, 200-crop OCR retention diagnostic, 100-question condition shuffle and paired statistics. These GPU and outcome checks have not yet passed at this point. Results will be in `results/summary.json` and `notebook13b_final_report.md` after completion. Existing Notebook 13 and Notebook 06 outputs are not modified.

## Recovery on 2026-11-30

Job 209734 failed during an atomic `best.pt.tmp` write at control step 500. The source was a full user quota (`Disk quota exceeded` was independently observed in Notebook 14), not a model gradient failure. Valid run-hash-matching checkpoints were loaded: FiLM `last.pt` step 800 and control `last.pt` step 400. The 51 MiB partial tmp was removed; the valid checkpoints were preserved. Job 215855 was cancelled after confirming the quota failure to avoid wasted GPU. After freeing 339,924,259 bytes and passing a 256 MiB write/fsync probe, job 215887 resumed with the same run hash and optimizer/RNG state. It reached control step 420 while Notebook 14 was also running.
