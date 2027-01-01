# External checkpoints

Download the original checkpoints from GitHub Releases · [S1b · LR4](https://github.com/ncat218/CS331-Latent-Restoration-TextVQA/releases/download/checkpoints-v1/S1b.pt) and [NB06 · no-PSU](https://github.com/ncat218/CS331-Latent-Restoration-TextVQA/releases/download/checkpoints-v1/no_psu_best.pt). Set `checkpoints.A_S1b` and `checkpoints.B_NB06` respectively in `configs/paths.local.json`. The live demo also needs a separate `A_S1b_blur` checkpoint. Local Replay needs no weights.

Verify file hashes against the table below before loading. Never infer a training step from a job ID. S1b 62,258 counts processed questions, corresponding to 15,565 optimizer updates; NB06 step 300 counts updates.

| ID | Method | Recorded step | SHA-256 | Source/config | Reported evaluation |
|---|---|---:|---|---|---|
| A_S1b | S1b full image | 62258 | e94d739466192bf61bb5ae158ea8a70841df84fe3fdb81dce359d905f951d77f | [../LR4/experiments/s1_11305/run.json](../LR4/experiments/s1_11305/run.json) | [../LR4/results/official_52963](../LR4/results/official_52963) |
| A_A2 | LLM attention LoRA | 62258 | 978e31823703d25b3731145b88e8590e62d74f7c7f76836716936001b2a06515 | [../LR4/experiments/s1_11305/run.json](../LR4/experiments/s1_11305/run.json) | [../LR4/results/official_52963](../LR4/results/official_52963) |
| A_Pre | Pre-Merger correction | None | 7e02b9e640c327767d206b98c7df88c90ec124bb188053ae4e865b3c40214a92 | [../LR4/experiments/pre_48633](../LR4/experiments/pre_48633) | [../LR4/results/official_52963](../LR4/results/official_52963) |
| SwinIR | SwinIR-M x4, DF2K pretrained | None | 4e78e33f22c1aa8a773db0cf4a7381bae97c2362c717f155439ebc690cbd9215 | [../LR4/scripts/setup_swinir_assets.sh](../LR4/scripts/setup_swinir_assets.sh) | [../LR4/results/vr_sr_166502](../LR4/results/vr_sr_166502) |
| B_NB06 | ROI Enhancer no-PSU | 300 | 57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54 | [../GaussianBlur/results/confirmation_audit/checkpoint_metadata.json](../GaussianBlur/results/confirmation_audit/checkpoint_metadata.json) | [../GaussianBlur/experiments/NB14](../GaussianBlur/experiments/NB14) |
| B_B1 | ROI Enhancer no-PSU | 300 | ab6a903b7bff72115e96baa8e3ad8fd4d351c081991bef9ad38ab95cb157e2b8 | [../GaussianBlur/results/confirmation_audit/checkpoint_metadata.json](../GaussianBlur/results/confirmation_audit/checkpoint_metadata.json) | [../GaussianBlur/experiments/notebook18b_blur_vs_lr4](../GaussianBlur/experiments/notebook18b_blur_vs_lr4) |
| B_B2 | ROI Enhancer no-PSU | 300 | a7c9a0fd61ff840da9b56fabbfbfb009f06bfeaf9b2cf5d58ecf514597edadb1 | [../GaussianBlur/results/confirmation_audit/checkpoint_metadata.json](../GaussianBlur/results/confirmation_audit/checkpoint_metadata.json) | [../GaussianBlur/experiments/notebook18b_blur_vs_lr4](../GaussianBlur/experiments/notebook18b_blur_vs_lr4) |
| A_S1a | A_S1a | None | UNCONFIRMED | [../LR4/experiments/s1_11305](../LR4/experiments/s1_11305) | [../LR4/results/official_52963](../LR4/results/official_52963) |
| A_A1 | A_A1 | None | UNCONFIRMED | [../LR4/experiments/s1_11305](../LR4/experiments/s1_11305) | [../LR4/results/official_52963](../LR4/results/official_52963) |
| A_S1b_blur | A_S1b_blur | None | UNCONFIRMED | [../LR4/experiments/post_report/blur_s1b_recovery_binding.json](../LR4/experiments/post_report/blur_s1b_recovery_binding.json) | [../LR4/results/official_52963](../LR4/results/official_52963) |

Download availability and original paths are in CHECKPOINT_MANIFEST.json. CHECKPOINT_REFERENCES.json preserves additional checkpoint records for VR/SR, crop, clean-only controls and cross-degradation. Those references are evidence, not a claim that all files still exist or have a public URL. Qwen model weights and Vision-RL² selector weights are separate dependencies documented in REPRODUCIBILITY.md.

## Additional checkpoint references

The JSON manifest additionally enumerates distinct hashed checkpoint records recovered from run metadata, including crop/global refits and controls. Their method labels, recorded step units and original source paths are kept as recorded. These files were not downloaded or revalidated as binary weights during export.

## Additional checkpoint references

The JSON manifest additionally enumerates distinct hashed checkpoint records recovered from run metadata, including crop/global refits and controls. Their method labels, recorded step units and original source paths are kept as recorded. These files were not downloaded or revalidated as binary weights during export.
