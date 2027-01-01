# Cost: warmed full-image inference

| Arm | p50 / p95 ms | Registered TFLOPs | Visual tokens |
|---|---:|---:|---:|
| A0__BLUR | 351.09 / 365.59 | 10.39186 | 932.6 |
| A0__BLUR2_THEN_LR4 | 350.46 / 364.71 | 10.39186 | 932.6 |
| A0__CLEAN | 348.41 / 364.69 | 10.39186 | 932.6 |
| A0__LR4 | 349.94 / 364.87 | 10.39186 | 932.6 |
| A0__LR4_THEN_JPEG50 | 348.35 / 364.46 | 10.39186 | 932.6 |
| BLUR__BLUR | 349.69 / 364.50 | 10.39368 | 932.6 |
| BLUR__BLUR2_THEN_LR4 | 349.77 / 363.79 | 10.39368 | 932.6 |
| BLUR__CLEAN | 349.21 / 364.78 | 10.39368 | 932.6 |
| BLUR__LR4 | 350.66 / 364.69 | 10.39368 | 932.6 |
| BLUR__LR4_THEN_JPEG50 | 349.15 / 364.40 | 10.39368 | 932.6 |
| LR4__BLUR | 351.21 / 364.08 | 10.39368 | 932.6 |
| LR4__BLUR2_THEN_LR4 | 349.58 / 364.00 | 10.39368 | 932.6 |
| LR4__CLEAN | 351.30 / 364.20 | 10.39368 | 932.6 |
| LR4__LR4 | 350.38 / 363.84 | 10.39368 | 932.6 |
| LR4__LR4_THEN_JPEG50 | 349.84 / 365.14 | 10.39368 | 932.6 |
| MIX__BLUR | 348.98 / 363.61 | 10.39368 | 932.6 |
| MIX__BLUR2_THEN_LR4 | 347.87 / 366.99 | 10.39368 | 932.6 |
| MIX__CLEAN | 352.75 / 363.81 | 10.39368 | 932.6 |
| MIX__LR4 | 349.72 / 366.62 | 10.39368 | 932.6 |
| MIX__LR4_THEN_JPEG50 | 350.28 / 364.93 | 10.39368 | 932.6 |
| S1b_11305__BLUR | 348.41 / 366.52 | 10.39368 | 932.6 |
| S1b_11305__BLUR2_THEN_LR4 | 349.27 / 364.03 | 10.39368 | 932.6 |
| S1b_11305__CLEAN | 349.90 / 363.50 | 10.39368 | 932.6 |
| S1b_11305__LR4 | 348.88 / 364.28 | 10.39368 | 932.6 |
| S1b_11305__LR4_THEN_JPEG50 | 352.43 / 364.65 | 10.39368 | 932.6 |

Fresh full-image prepare + frozen vision + S1b if enabled + frozen LLM, native visual token count. No crop, detector, or selector.

Registered operator FLOPs, not TFLOP/s; excludes unsupported operators. All model weights loaded concurrently for evaluation; allocated peak is not isolated per-model residency.
