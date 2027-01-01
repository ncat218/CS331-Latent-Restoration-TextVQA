# Source audit

- Project source copied into this new directory; source files in earlier notebooks were not modified.
- The only copied-source change is one dtype mapping line in `src/qwen_wrap.py`: add `bf16 -> torch.bfloat16` to the existing loader. All other source modules match the reference copy byte-for-byte.
- Original NB06 adaptive preprocessing remains: global max 1024?28? pixels; ROI `fit_roi_crop` max 512?28? and min 256?28?; blur radius 2; locked 20% ROI expansion. Image tokens therefore vary. The explicit user choice supersedes the attachment's fixed 288+288 count.
- The NB06 `EnhancedROIHook` is used without alteration: only ROI visual tokens are replaced; global visual tokens remain unchanged.
- The gradient probe confirmed the ROI hook fired once, changed ROI features, and left global features bit-identical.
- The prior FP16 A/B predictions cannot be reused under this BF16 language precision; all six arms receive fresh matched evaluation.
- Training/evaluation scripts and config have a SHA256 run lock. Checkpoints resume only against that lock.
