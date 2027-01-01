# Workflow B · PlugNet-inspired ROI Enhancer

The proposed no-PSU Enhancer changes ROI latent features while retaining a global-image stream. It fuses features from ViT blocks 7, 15, 23 and 31 with post-Merger features, then uses DWConv/MLP, a scalar residual gate and a norm cap. The original Qwen parameters stay frozen. Main training is OCR cross-entropy, not a detector loss; transcripts are training targets, not extra OCR text supplied at inference. The verified module has 12,900,353 parameters. NB06's main checkpoint is no_psu_best.pt at update 300. NB14 provides VQA evaluation/diagnostics; NB15 compares global and ROI inputs.

## Install and data

Use the root installation and configure local TextVQA, TextOCR, Qwen cache and checkpoint paths. Preserve the original notebooks' manifests and sampling guards. A budget of 800 updates × 8 crops is 6,400 crop presentations, not proof of 6,400 distinct source images. B1/B2 checkpoints are separate cross-degradation experiments. Their training and initialization guards are preserved under experiments/notebook18b_blur_vs_lr4.

## Training

The actual NB06 training code is preserved in src/snapshots/kaggle_NB00_NB07/06_psu_ablation_resume.ipynb and its src/ modules. Notebook outputs have been cleared, while code cells are unchanged. Read README_KAGGLE.md in that snapshot for the original dataset layout. Generate a path-adapted copy outside this repository rather than editing the snapshot.

```bash
python tools/prepare_notebook.py --notebook GaussianBlur/src/snapshots/kaggle_NB00_NB07/06_psu_ablation_resume.ipynb --input-root /external/input --work-root /external/work --output /external/work/06_local.ipynb
```

Open that notebook using a GPU kernel with the recorded dependencies and arrange its input artifacts as declared in its setup cells. nbconvert is optional and is not an installed reader dependency. Existing historical resumptions require their original checkpoint/input bundles; the export does not include weights. B1/B2 training uses the preserved notebook18b source and guards, rather than assuming NB06 and B1 are identical files.

## Inference and evaluation

```bash
python GaussianBlur/scripts/infer.py --image /path/example.jpg --question "What is written here?" --box 10 20 400 300
```

This qualitative helper applies GaussianBlur(radius=2), expands the supplied original-image xyxy box by 20%, and compares global+ROI with and without the no-PSU Enhancer. Manual boxes are not claimed as automatic-grounding benchmark results. Use demo/start.py for live question-guided grounding. Exact NB14/NB15 evaluations use their archived configs and manifests; their precision, prompts and resize policy must not be replaced with the shared demo protocol.

See ../EXPERIMENT_INDEX.md for source/result links, ../docs/CHECKPOINT_MANIFEST.md for retrieval and hashes, and docs/ for the original workflow report/audits. [D01 · job 534052](results/post_report/D01_534052/report.md) measured Raw and NB06 on H200 MIG 2g.35gb with shared grounding. The 100 measured images follow five warmups. Three cases fell back to the global image. D02 remains unverified.

| Blur r=2 | Composed p50 (s) | p95 (s) | Median registered GFLOPs (12 cases) |
|---|---:|---:|---:|
| Raw | 1.3466 | 2.3802 | 25176.629 |
| NB06 | 1.3524 | 2.2876 | 25180.480 |

These synchronized stage sums exclude model loading and network time. Enhancer FLOPs are already included. This is a cost measurement only.
