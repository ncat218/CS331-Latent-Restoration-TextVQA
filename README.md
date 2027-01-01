# CS331 · Latent Restoration for TextVQA

Source submission for Advanced Computer Vision. Two workflows restore visual features before the frozen Qwen2.5-VL-3B decoder. Neither proposed workflow reconstructs RGB images. SwinIR is a pixel-restoration control. A2 is a separate LoRA control, not the frozen-backbone proposed method.

| Workflow | Pipeline | Entry point |
|---|---|---|
| A · LR4 | Image → bicubic downsample ×4 and upsample → frozen ViT + Merger → S1b residual correction → frozen Qwen LLM + question → answer | [LR4/README.md](LR4/README.md) |
| B · Gaussian Blur | Blurred image + question → grounded ROI → global image and ROI encoding → no-PSU Enhancer corrects ROI features → frozen Qwen LLM → answer | [GaussianBlur/README.md](GaussianBlur/README.md) |
| Shared demo | HTTP server, HTML/JavaScript, both restoration workflows | [demo/README.md](demo/README.md) |

## Install and configure

Use Python 3.10. Install a CUDA-compatible PyTorch and torchvision build first. The exact measured HPC package versions are recorded with each run; do not assume arbitrary newer builds reproduce timing or token outputs.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp configs/paths.example.json configs/paths.local.json
```

Fill dataset, Hugging Face cache and external checkpoint paths. Follow [reproduction instructions](docs/REPRODUCIBILITY.md) before running inference. The reader and selector use different Transformers versions and need separate environments. Download datasets from their official providers under their terms. No dataset images, model weights, credentials or private keys are bundled.

```bash
python LR4/scripts/infer.py --help
python GaussianBlur/scripts/infer.py --help
python demo/start.py --check
```

The last command requires the three demo checkpoints and checks their manifest hashes where available. Missing hashes are explicitly marked unconfirmed.

## Evidence and reproduction

- [Experiment index](EXPERIMENT_INDEX.md) maps source versions, configurations and results.
- [Checkpoint manifest](docs/CHECKPOINT_MANIFEST.md) records verified hashes, steps and missing download links.
- [Export review](CS331_GITHUB_EXPORT_MANIFEST.md) records coverage, exclusions and limitations.
- [Validation](docs/VALIDATION.json) separates static checks from GPU execution, which was not rerun for this export.
- [Full tree](docs/TREE.txt) and [file inventory](docs/FILE_INVENTORY.csv) list actual exported files and hashes.
- [Reports](docs/report/) and [slides](docs/slides/) are archived presentation artifacts, not substitutes for run metadata.

Original source snapshots are retained separately. Historical scripts and Slurm files may contain provenance paths from HPC or Kaggle. Portable entry points read configs/paths.local.json. Do not launch an archived Slurm file unchanged. Later course-feedback experiments T01–T06 and D01 are labeled separately from the original course results. D01 is incomplete and must not be cited as a completed benchmark.

This source export is prepared for the CS331 submission repository. Checkpoint hosting, source licensing and any final report replacement remain to be confirmed; see the export manifest for unresolved provenance. See [third-party notices](docs/THIRD_PARTY_NOTICES.md).
