# Notebook 12 source audit

- The experiment uses the frozen Qwen loader, ROI hook, OCR prompt, optimizer recipe and checkpoint format in the Notebook 06-09 project source. The source is copied to a new Notebook 12 directory; earlier notebooks are not edited.
- `cam12.py` retains the Full Enhancer's projected four vision levels, post-merger projection, spatial depthwise convolution, MLP, learned scalar and per-token residual norm cap. The shared trunk is exposed before the zero-initialized residual projection so auxiliary losses can update it.
- `targets12.py` maps TextOCR word polygons to the actual dynamic post-merger ROI grid. B/C/D use word-region area coverage. E0/E/F/G/H/H0 use DejaVu Sans glyphs rendered per retained word and approximately placed inside each word polygon. Unsupported glyph words do not receive glyph loss; OCR CE remains.
- C/D gate only the predicted residual, before the historical cap. E0/E auxiliary branches do not affect inference output. F/G/H/H0 infer glyph features from blurred visual tokens, never from ground-truth text.
- G and H use canonical features as queries and recognition features as keys/values. H uses grouped offsets, bilinear `grid_sample`, `align_corners=False`, dynamic H/W and a zero-offset H0 control. Both use the same dynamic positional encoding policy.
- CPU tests cover rectangular/dynamic grids, identity sampling, output order, finite gradients, auxiliary gradient into the shared trunk and zero-init output identity. GPU calibration and the nine small-set gates are separate live checks.
- Changes in capacity between A/B/E/F/G/H remain a confound; parameter counts and latency are reported separately.
