# Locked Notebook 12 experiment plan

Reference A: historical Notebook 06 no-PSU Full Enhancer at step 800; best is secondary. New B/C/D/E0/E/F/G/H/H0 each train 800 updates on the exact Notebook 06 OCR presentation order, effective batch 8, radius-2 Gaussian blur and frozen Qwen. All start from the same historical shared Enhancer initialization, with independent optimizers. Branch heads use deterministic initialization.

Main comparisons: B-A, C-B, D-C, E-A, F-E, G-F, H-G. Controls: E-E0 (class awareness with same synthetic glyph geometry) and H-H0 (learned offsets). OCR holdout capped macro CER alone selects each best checkpoint. The 1,000-question TextVQA evaluation is retrospective and cannot select architecture, loss coefficient, or checkpoint.

Auxiliary weights were calibrated on training crops after a disposable two-step CE warm-up. Binary polygon coverage gives annotated positive cells weight 1 and uncertain exterior weight 0.1. The glyph target is an approximate per-word font rendering and is not a character-level annotation. No ground-truth target is used in inference. All final residuals are subject to the historical per-token cap.

GPU and storage: branches train sequentially on one H200 MIG allocation, independent of Notebook 10/11 jobs. The local background archiver verifies SHA-256 before moving optional intermediate checkpoint files from the Danh server to `E:\vqa_task\output\nb12\archived_intermediate_checkpoints`. Step 0, 300, 800, best and last remain on the server. The final ZIP must be assembled only after all server and local checkpoint files are verified.
