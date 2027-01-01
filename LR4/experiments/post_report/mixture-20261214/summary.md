# Matched S1b: LR4 / Blur / mixed-domain training

2195 images / 3473 questions, val_inner.

| arm | Accuracy % | Tokens |
|---|---:|---:|
| A0__BLUR | 69.997 | 929.5 |
| A0__BLUR2_THEN_LR4 | 61.503 | 929.5 |
| A0__CLEAN | 83.850 | 929.5 |
| A0__LR4 | 65.554 | 929.5 |
| A0__LR4_THEN_JPEG50 | 65.033 | 929.5 |
| BLUR__BLUR | 72.165 | 929.5 |
| BLUR__BLUR2_THEN_LR4 | 63.138 | 929.5 |
| BLUR__CLEAN | 85.393 | 929.5 |
| BLUR__LR4 | 67.213 | 929.5 |
| BLUR__LR4_THEN_JPEG50 | 66.398 | 929.5 |
| LR4__BLUR | 72.773 | 929.5 |
| LR4__BLUR2_THEN_LR4 | 63.331 | 929.5 |
| LR4__CLEAN | 85.603 | 929.5 |
| LR4__LR4 | 66.677 | 929.5 |
| LR4__LR4_THEN_JPEG50 | 66.749 | 929.5 |
| MIX__BLUR | 72.554 | 929.5 |
| MIX__BLUR2_THEN_LR4 | 63.282 | 929.5 |
| MIX__CLEAN | 85.171 | 929.5 |
| MIX__LR4 | 66.599 | 929.5 |
| MIX__LR4_THEN_JPEG50 | 66.582 | 929.5 |
| S1b_11305__BLUR | 73.234 | 929.5 |
| S1b_11305__BLUR2_THEN_LR4 | 63.858 | 929.5 |
| S1b_11305__CLEAN | 86.090 | 929.5 |
| S1b_11305__LR4 | 67.221 | 929.5 |
| S1b_11305__LR4_THEN_JPEG50 | 67.233 | 929.5 |

| target minus reference | Delta pp [95% image-cluster CI] |
|---|---:|
| BLUR__BLUR - A0__BLUR | +2.168 [+1.228; +3.115] |
| BLUR__BLUR2_THEN_LR4 - A0__BLUR2_THEN_LR4 | +1.635 [+0.719; +2.544] |
| BLUR__CLEAN - A0__CLEAN | +1.543 [+0.661; +2.422] |
| BLUR__LR4 - A0__LR4 | +1.659 [+0.776; +2.546] |
| BLUR__LR4_THEN_JPEG50 - A0__LR4_THEN_JPEG50 | +1.365 [+0.430; +2.303] |
| LR4__BLUR - A0__BLUR | +2.776 [+1.846; +3.719] |
| LR4__BLUR2_THEN_LR4 - A0__BLUR2_THEN_LR4 | +1.828 [+0.942; +2.697] |
| LR4__CLEAN - A0__CLEAN | +1.754 [+0.888; +2.605] |
| LR4__LR4 - A0__LR4 | +1.123 [+0.203; +2.014] |
| LR4__LR4_THEN_JPEG50 - A0__LR4_THEN_JPEG50 | +1.716 [+0.805; +2.632] |
| MIX__BLUR - A0__BLUR | +2.557 [+1.623; +3.496] |
| MIX__BLUR - BLUR__BLUR | +0.389 [-0.197; +0.968] |
| MIX__BLUR - LR4__BLUR | -0.219 [-0.806; +0.353] |
| MIX__BLUR - S1b_11305__BLUR | -0.680 [-1.331; -0.057] |
| MIX__BLUR2_THEN_LR4 - A0__BLUR2_THEN_LR4 | +1.779 [+0.872; +2.669] |
| MIX__BLUR2_THEN_LR4 - BLUR__BLUR2_THEN_LR4 | +0.144 [-0.448; +0.729] |
| MIX__BLUR2_THEN_LR4 - LR4__BLUR2_THEN_LR4 | -0.049 [-0.603; +0.504] |
| MIX__BLUR2_THEN_LR4 - S1b_11305__BLUR2_THEN_LR4 | -0.576 [-1.157; -0.009] |
| MIX__CLEAN - A0__CLEAN | +1.322 [+0.442; +2.215] |
| MIX__CLEAN - BLUR__CLEAN | -0.222 [-0.837; +0.379] |
| MIX__CLEAN - LR4__CLEAN | -0.432 [-0.985; +0.124] |
| MIX__CLEAN - S1b_11305__CLEAN | -0.919 [-1.517; -0.320] |
| MIX__LR4 - A0__LR4 | +1.045 [+0.103; +1.983] |
| MIX__LR4 - BLUR__LR4 | -0.613 [-1.188; -0.055] |
| MIX__LR4 - LR4__LR4 | -0.078 [-0.659; +0.494] |
| MIX__LR4 - S1b_11305__LR4 | -0.622 [-1.230; -0.026] |
| MIX__LR4_THEN_JPEG50 - A0__LR4_THEN_JPEG50 | +1.549 [+0.622; +2.488] |
| MIX__LR4_THEN_JPEG50 - BLUR__LR4_THEN_JPEG50 | +0.184 [-0.434; +0.794] |
| MIX__LR4_THEN_JPEG50 - LR4__LR4_THEN_JPEG50 | -0.167 [-0.728; +0.400] |
| MIX__LR4_THEN_JPEG50 - S1b_11305__LR4_THEN_JPEG50 | -0.651 [-1.272; -0.020] |
| S1b_11305__BLUR - A0__BLUR | +3.236 [+2.307; +4.213] |
| S1b_11305__BLUR2_THEN_LR4 - A0__BLUR2_THEN_LR4 | +2.355 [+1.492; +3.213] |
| S1b_11305__CLEAN - A0__CLEAN | +2.240 [+1.367; +3.092] |
| S1b_11305__LR4 - A0__LR4 | +1.667 [+0.729; +2.592] |
| S1b_11305__LR4_THEN_JPEG50 - A0__LR4_THEN_JPEG50 | +2.200 [+1.298; +3.110] |

One training seed. Pointwise 95% CIs are not simultaneous; primary-family randomization p-values use Holm adjustment.
No token pruning. Native full-image reader throughout. Ground-truth masks, if used, are diagnostic only.
