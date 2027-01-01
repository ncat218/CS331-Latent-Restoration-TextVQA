# Notebook 12 paper and code audit

Sources: [CAM paper](https://arxiv.org/pdf/2402.13643), [CAM official repository](https://github.com/MelosY/CAM) at `220cdbe86552cee1192077fb845d25f521a062b8`, [PlugNet paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123600154.pdf), and the project's `kaggle/src/enhancer.py`.

## Verified CAM implementation

- `models/rec_modules/decoder_utils.py::BinaryDecoder` predicts character-channel masks and exposes intermediate multiscale features. Its final class count depends on the selected loss.
- `dataset/render_text_mask.py::render_normal` uses a standard font and character bounding boxes. `dataset/dataset_lmdb.py` places character alpha masks into class channels and resizes to 64 x 16. This assumes a single rectified text image/sequence, unlike a contextual TextVQA ROI.
- `models/rec_modules/fuse_utils.py::FuseModel` downsamples segmentation features and fixes `q_size=(2,32)`. `DAttentionFuse` forms queries from canonical features, keys/values from sampled recognition features; grouped learned offsets and `grid_sample(..., mode='bilinear', align_corners=False)` use a y/x internal convention and swap to x/y for sampling. The relative position table is tied to the configured grid.
- `models/rec_model.py::forward` rectifies a cropped text-line image with TPS, runs its image encoder, obtains `pred_binary` and intermediate `binary_feats`, fuses those with recognition features through `FuseModel`, then sends the fused sequence to its text decoder. Notebook 12 has no TPS or CAM decoder and operates on Qwen post-merger ROI features.
- `main_finetune.py` constructs the CAM model and may load a pretrained checkpoint while dropping decoder, mask-token, projection, and prediction keys. `engine_finetune.py` computes recognition loss plus `args.loss_weight_binary * loss_binary`; binary loss is selected by `args.binary_loss_type`. Thus the official training path is joint segmentation and recognition, with a configurable auxiliary coefficient.
- The [paper](https://arxiv.org/pdf/2402.13643) describes weighted pixel-level supervision. The active `script/train.sh` instead selects `BanlanceMultiClassCrossEntropyLoss`, `--loss_weight_binary 1.5`; `cfg.py` defaults to `DiceLoss`. `engine_finetune.py` dispatches the selected loss. These are distinct recipes, so Notebook 12 will not claim an exact reproduction.
- In the [paper's Table 6](https://arxiv.org/pdf/2402.13643), the baseline average is 77.8, adding class-agnostic mask supervision gives 78.0, class-aware mask supervision 78.5, and aligned fusion with class-aware supervision 79.3. These are CAM STR benchmark averages, not expected TextVQA gains.
- In the [paper's Table 7](https://arxiv.org/pdf/2402.13643), aligned fusion averages 79.3 versus 78.6 for Add and 78.7 for Cross Attention. Notebook 12's F/G/H controls are inspired by this comparison but use a different frozen-Qwen architecture and contextual ROI geometry.

## Current project interface

`Enhancer` sums projected frozen vision levels and post-merger tokens into a trainable shared trunk, applies GELU, a residual depthwise 3 x 3 spatial convolution, an MLP, and a zero-initialized output projection. `forward` multiplies by a learned scalar and applies the historical **per-token** residual norm cap before adding to the original 2048-dimensional post-merger feature. ROI tokens are row-major `(h*w, 2048)`, with dynamic `(h,w)`. The Qwen vision encoder, merger and language model are frozen. This is a PlugNet-inspired latent adaptation, not PlugNet's original network.

## Notebook 12 adaptation and hypotheses

- B/C/D: supervise word-polygon coverage using a head connected to the trainable shared trunk. The mask is **word-region coverage**, not a pixel-accurate glyph mask. C and D apply its predicted probability to the residual before the historical cap.
- E/F/G/H: use deterministic, spatially positioned synthetic glyph targets derived from training-only word transcripts and polygon geometry. They are approximate supervision because TextOCR does not give character boundaries. E is auxiliary only; F adds glyph features; G uses regular attention; H uses dynamic-grid grouped deformable sampling. All operate on blurred ROI features at inference.
- The zero-initialized historical output means an auxiliary gradient can initially reach the shared trunk while OCR gradients first reach the output projection. Gradient checks and coefficient calibration must account for this.
- Residual addition, regular attention and deformable attention are separate hypotheses. Higher parameter count is a confound. No strategy is expected to win in advance.

## Not yet verified

The GlyphSR secondary reference is not needed to reproduce CAM and will not be described as implemented. Full training, Qwen integration, numerical masks, and downstream effects require separate correctness gates and experiments. No Notebook 10/11 outcome will be used to choose Notebook 12 architecture.
