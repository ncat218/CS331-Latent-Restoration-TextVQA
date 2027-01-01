# Notebook 12 numerical recovery audit

The first training job, Slurm `202654`, failed after completing branches B and C at 800 updates. Branch D had completed 38 updates but had no full checkpoint after step 0. Its next update produced a nonfinite gradient under AMP. The original `train12.py` raised before `GradScaler.step/update`, so no optimizer update occurred for the failing batch. The error was a numerical training failure, not a TextOCR charset warning.

The completed B/C checkpoint hashes are:

- B `step_800.pt`: `ab672799a395b5849938b423d0abb18ad93dd4e1e6612af01fa374a211db3e64`
- C `step_800.pt`: `d9bda85f3bb75707f797909c975567c9f8ea672071f5baab750d34c892c0d568`

The original D step-0 `last.pt` was copied to `work/failed_attempt_202654/d_last_step0.pt` (SHA256 `baaf6d0cf1709be871eee24ca4ea40c71156204a4a10f49151aed2da5ebb77e5`). The partial D training log was moved to the same directory. Branch D restarts from its step-0 full checkpoint, including optimizer, scheduler, scaler and RNG state. B/C resume from their completed full checkpoints without further updates.

`train12.py` remains unchanged (SHA256 `d5b2db502fb148654dd2cad9cb4230919622a3eca75c352eb0ece4ada7fe3cd9`). The new `train12_recovery.py` (SHA256 `bd1804a3b856c577a4d7de0cc7fc57bbc1755158a69c2bc4183a2c90be07d50a`) preserves the original experiment run hash but records its own source hash separately in `training_recovery_manifest.json` and newly saved checkpoints. Its sole optimization-policy change is to let AMP `GradScaler` skip a nonfinite-gradient step, reduce the loss scale, and retry the same eight samples at the same optimizer step. The scheduler and sample index advance only after a successful update. Eight failed retries abort the job.

Recovery training job: `203533`. The former evaluation job `202735` could never satisfy its dependency and was cancelled. Replacement evaluation job `203544` depends on successful recovery training. This is a numerical stability intervention made after observing a failed run; it must be disclosed when interpreting comparisons. All successfully completed optimizer updates use the original loss, architecture, target, sample order, and coefficients.
