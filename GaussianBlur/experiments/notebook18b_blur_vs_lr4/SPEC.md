# Notebook 18b: Blur versus LR4 ROI feature enhancement

## Objective
Measure whether the NB06 no-PSU ROI Enhancer transfers from Gaussian blur to Tuan's LR4. Retrain two matched arms where only degradation changes. Running NB18 jobs remain untouched.

## Source facts already checked
NB06 no-PSU best.pt: optimizer step 300; SHA256 57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54. The remote NB07 input copy has this hash. NB06 pool: 553112 eligible word positions. Training: 800 updates x effective batch 8 = 6400 crop exposures. Checkpoint rule: minimum holdout capped macro CER on 150 crops.
Tuan qlrg/data.py: protocol rgb-raw-orientation-pillow11.3.0-bicubic-floor-div4-up-original-v1. The bicubic_control function resizes RGB clean to max(1,W//4) x max(1,H//4) and back to W x H, both Pillow BICUBIC. No explicit noise, extra blur, or compression in this function. Runtime version still needs checking.

## Locked matrix
A0 raw Blur; A1 raw LR4; A2 NB06 Blur; A3 NB06 zero-shot LR4.
B1/B2: same architecture, initialization, OCR samples/labels/order, optimizer, batch 8, 800 updates, validation and checkpoint selection. Only degradation changes.
C1-C4: evaluate B1/B2 on Blur and LR4. D1-D4: clean-ROI oracle diagnostics only.

## Gates before GPU
Verify source code and image paths, dataset matching by identity, train/dev/eval image disjointness, ROI xyxy mapping and corresponding content region, and actual token counts. Failed gates block GPU work; no dataset substitution.

## Statistics
On the same question/image IDs: Gain_Blur = enhanced Blur - raw Blur, Gain_LR4 = enhanced LR4 - raw LR4, Delta_Gain = Gain_LR4 - Gain_Blur. Paired image-cluster bootstrap with fixed seed. A CI containing zero does not prove equivalence. Historical and extended budgets are separate.

## Status
Audit underway. No results are fabricated. All writes are under this directory. NB18 remains untouched.

## P1 versus P2 preprocessing
P1 is the primary matched comparison: Tuan bicubic LR4 pixels pass through the fixed NB06 two-image Qwen processor and prompt, just like Blur. Tuan native Qwen configuration differs (BF16, fast processor, min_pixels 3136, max_pixels 786432, one-image prompt, repetition penalty 1.05). P2 must be a separate two-image adaptation and cannot be called equivalent to P1 without measured token and prediction parity. No P1/P2 results are pooled.
