# Notebook 08 architecture audit

Source inspected: `kaggle/src/enhancer.py`, `qwen_wrap.py`, `config.py`, `train_llm.py`, and `research/psu_ablation/reference_plugnet/models/resnet_aster.py`. The project specification path named in the request is absent in this workspace; the actual source and Notebook 06 artifacts govern this experiment.

Qwen2.5-VL-3B vision blocks **7, 15, 23, 31** are tapped in that order. Each block returns `(N_pre, 1280)` in window order. `qwen_wrap.regroup_level` groups four patches into `(N, 5120)` and uses the inverse window index to restore row-major merged order. The post-merger ROI has `(N, 2048)`, with `N=h*w`; Qwen's merge factor is 2 and image patch size 14, so a merged token spans 28×28 resized pixels. The same `(h,w)` and row-major order feed all variants. `EnhancedROIHook` replaces only the ROI slice after merger; global tokens remain unmodified. `VisionGuard` casts the visual output for the FP16 language model and clamps finite values to ±65504, while recording nonfinite/clamp diagnostics.

The current Enhancer has four `LayerNorm(5120) -> Linear(5120,512)` paths and one `LayerNorm(2048) -> Linear(2048,512)` post-merger path. It **adds** their projections (no concatenation or cross-level attention), applies GELU, then adds a depthwise 3×3 convolution on `(1,512,h,w)`. The remaining path is `Linear(512,512) -> GELU -> Linear(512,2048)`. The final linear layer is zero initialized, and a trainable scalar alpha starts at 0.1. Its output `u` is capped per token at `0.5 * ||post||`, then added to the raw post-merger ROI token. All variants keep that residual base, cap, alpha, normalization, pointwise MLP, and output projection.

| Variant | Level projections | Depthwise operation | Trainable parameters |
|---|---|---|---:|
| A Full | 7, 15, 23, 31 | 3×3 | 12,900,353 |
| B Single-level | 31 only | 3×3 | 5,003,777 |
| C No spatial | 7, 15, 23, 31 | 1×1 | 12,896,257 |

B preserves the final tap's original initialized projection weights; C initializes its 1×1 kernel from the center of Full's 3×3 kernel. All other shared initial parameters match when built with the same PyTorch version and seed. B removes 7,896,576 parameters. C removes 4,096 parameters. These are component and capacity ablations, not parameter-matched causal isolation.

In [PlugNet](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123600154.pdf), FEM aligns and **concatenates** CNN feature maps from multiple depths, while FSM preserves feature map resolution and uses a 1×1 convolution plus reshape for the recognizer. The Qwen adaptation instead sums projected ViT block features and has a local depthwise 3×3 operation. B tests this project's FEM-inspired sum; C tests this project's local spatial operation. C is **not** an ablation of PlugNet's original FSM, and the frozen Qwen vision encoder still performs spatial contextual processing.

CPU checks passed for parameter sharing, shapes, identity initialization, finite gradients, and absence of cross-token influence inside C's ablated operation. GPU hook and end-to-end checks remain runtime gates.
