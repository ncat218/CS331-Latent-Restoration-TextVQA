# Notebook 10 experiment plan

## Locked comparison

Train one new Full Enhancer from the verified Notebook 06 initialization for 800 optimizer updates. Keep the Notebook 06 no-PSU historical training run as the fixed-radius reference. Use the same 6,400 OCR sample presentations and their original order. Assign Gaussian blur radii using a separate seed and exact counts: radius 0/1/2/3/4 = 640/1280/2560/1280/640. Apply blur to each original full image before contextual cropping. The new arm uses OCR cross entropy only; Qwen remains frozen.

Primary comparison: new multi-severity step 800 versus Notebook 06 no-PSU step 800. Two locked TextVQA outcomes: radius-2 accuracy and the average over five radii. Use image-cluster bootstrap and Holm correction for these two tests. Secondary comparison: each arm's checkpoint selected by its radius-2 OCR holdout. Never select from TextVQA.

Evaluation uses the exact Notebook 09 fixed-ROI cohort of 1,000 TextVQA questions and 200 TextOCR crops at each radius. Previously computed raw and Notebook 06 best predictions are reused only after source, checkpoint, manifest, image, and ROI digest verification. New predictions are generated for Notebook 06 step 800 and the new step-800/best checkpoints.

All five integer severities are in the new training distribution. This is a retrospective single-seed evaluation on previously viewed cohorts. Radius-2 performance is the primary practical criterion; a gain in average robustness alone does not warrant replacing the Notebook 06 reference.

The training and inference run uses one H200 MIG allocation with checkpoint/resume. Outputs and checkpoints are written only in the new Notebook 10 directory under Danh.
