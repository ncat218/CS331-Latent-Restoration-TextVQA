# SR matrix: 3166 images, 5000 questions

| arm | accuracy | tokens | fallbacks | pipeline p50 ms (approx) |
|---|---:|---:|---:|---:|
| LR4__A0__fair576__full | 62.51 | 576 | 0 | 167 |
| LR4__A0__fair576__crop | 61.38 | 576 | 10 | 323 |
| LR4__A0__fair576__fusion | 63.89 | 576 | 10 | 324 |
| LR4__A0__native__full | 63.89 | 929 | 0 | 247 |
| LR4__A0__native__crop | 62.22 | 393 | 10 | 302 |
| LR4__A0__native__fusion | 65.73 | 1321 | 10 | 487 |
| LR4__A2__fair576__full | 65.25 | 576 | 0 | 181 |
| LR4__A2__fair576__crop | 63.31 | 576 | 10 | 336 |
| LR4__A2__fair576__fusion | 66.00 | 576 | 10 | 336 |
| LR4__A2__native__full | 65.14 | 929 | 0 | 264 |
| LR4__A2__native__crop | 64.46 | 393 | 10 | 310 |
| LR4__A2__native__fusion | 67.51 | 1321 | 10 | 498 |
| SR__A0__fair576__full | 67.11 | 576 | 0 | 481 |
| SR__A0__fair576__crop | 65.38 | 576 | 10 | 635 |
| SR__A0__fair576__fusion | 68.99 | 576 | 10 | 636 |
| SR__A0__native__full | 67.45 | 929 | 0 | 559 |
| SR__A0__native__crop | 66.87 | 393 | 10 | 601 |
| SR__A0__native__fusion | 69.21 | 1321 | 10 | 791 |
| SR__A2__fair576__full | 70.17 | 576 | 0 | 494 |
| SR__A2__fair576__crop | 67.76 | 576 | 10 | 648 |
| SR__A2__fair576__fusion | 71.16 | 576 | 10 | 649 |
| SR__A2__native__full | 70.05 | 929 | 0 | 573 |
| SR__A2__native__crop | 68.72 | 393 | 10 | 616 |
| SR__A2__native__fusion | 71.28 | 1321 | 10 | 808 |

## SR minus LR4

| contrast | delta pp [95% CI] | up / down |
|---|---|---|
| SR__A0__fair576__full - LR4__A0__fair576__full | +4.60 [+3.61; +5.60] | 531 / 282 |
| SR__A0__fair576__crop - LR4__A0__fair576__crop | +4.00 [+3.01; +4.97] | 529 / 314 |
| SR__A0__fair576__fusion - LR4__A0__fair576__fusion | +5.09 [+4.21; +6.00] | 516 / 235 |
| SR__A0__native__full - LR4__A0__native__full | +3.56 [+2.57; +4.58] | 531 / 339 |
| SR__A0__native__crop - LR4__A0__native__crop | +4.65 [+3.67; +5.62] | 560 / 311 |
| SR__A0__native__fusion - LR4__A0__native__fusion | +3.48 [+2.57; +4.42] | 488 / 298 |
| SR__A2__fair576__full - LR4__A2__fair576__full | +4.91 [+3.96; +5.90] | 520 / 255 |
| SR__A2__fair576__crop - LR4__A2__fair576__crop | +4.46 [+3.47; +5.43] | 537 / 295 |
| SR__A2__fair576__fusion - LR4__A2__fair576__fusion | +5.16 [+4.27; +6.05] | 506 / 222 |
| SR__A2__native__full - LR4__A2__native__full | +4.91 [+3.95; +5.88] | 536 / 268 |
| SR__A2__native__crop - LR4__A2__native__crop | +4.27 [+3.25; +5.27] | 529 / 307 |
| SR__A2__native__fusion - LR4__A2__native__fusion | +3.77 [+2.84; +4.71] | 479 / 279 |

## Layouts

| contrast | delta pp [95% CI] | up / down |
|---|---|---|
| LR4__A0__fair576__crop - LR4__A0__fair576__full | -1.13 [-2.13; -0.13] | 395 / 457 |
| LR4__A0__fair576__fusion - LR4__A0__fair576__full | +1.38 [+0.44; +2.33] | 418 / 358 |
| LR4__A0__fair576__fusion - LR4__A0__fair576__crop | +2.51 [+1.54; +3.49] | 480 / 354 |
| LR4__A0__native__crop - LR4__A0__native__full | -1.67 [-2.65; -0.72] | 337 / 441 |
| LR4__A0__native__fusion - LR4__A0__native__full | +1.84 [+1.22; +2.48] | 235 / 134 |
| LR4__A0__native__fusion - LR4__A0__native__crop | +3.51 [+2.65; +4.36] | 425 / 229 |
| LR4__A2__fair576__crop - LR4__A2__fair576__full | -1.95 [-2.94; -0.94] | 382 / 485 |
| LR4__A2__fair576__fusion - LR4__A2__fair576__full | +0.75 [-0.15; +1.66] | 370 / 342 |
| LR4__A2__fair576__fusion - LR4__A2__fair576__crop | +2.70 [+1.77; +3.63] | 471 / 324 |
| LR4__A2__native__crop - LR4__A2__native__full | -0.69 [-1.60; +0.26] | 353 / 393 |
| LR4__A2__native__fusion - LR4__A2__native__full | +2.37 [+1.78; +2.99] | 237 / 111 |
| LR4__A2__native__fusion - LR4__A2__native__crop | +3.06 [+2.26; +3.86] | 363 / 200 |
| SR__A0__fair576__crop - SR__A0__fair576__full | -1.74 [-2.73; -0.74] | 367 / 464 |
| SR__A0__fair576__fusion - SR__A0__fair576__full | +1.87 [+0.98; +2.78] | 412 / 316 |
| SR__A0__fair576__fusion - SR__A0__fair576__crop | +3.61 [+2.69; +4.55] | 493 / 301 |
| SR__A0__native__crop - SR__A0__native__full | -0.58 [-1.47; +0.31] | 338 / 374 |
| SR__A0__native__fusion - SR__A0__native__full | +1.76 [+1.13; +2.40] | 232 / 134 |
| SR__A0__native__fusion - SR__A0__native__crop | +2.34 [+1.58; +3.10] | 341 / 202 |
| SR__A2__fair576__crop - SR__A2__fair576__full | -2.40 [-3.35; -1.47] | 333 / 464 |
| SR__A2__fair576__fusion - SR__A2__fair576__full | +1.00 [+0.15; +1.82] | 349 / 297 |
| SR__A2__fair576__fusion - SR__A2__fair576__crop | +3.40 [+2.49; +4.31] | 477 / 289 |
| SR__A2__native__crop - SR__A2__native__full | -1.33 [-2.19; -0.46] | 303 / 384 |
| SR__A2__native__fusion - SR__A2__native__full | +1.23 [+0.67; +1.81] | 188 / 124 |
| SR__A2__native__fusion - SR__A2__native__crop | +2.56 [+1.81; +3.32] | 331 / 184 |

## Headline

| contrast | delta pp [95% CI] | up / down |
|---|---|---|
| SR__A0__native__fusion - LR4__A0__native__full | +5.31 [+4.31; +6.35] | 592 / 303 |
| SR__A2__native__fusion - LR4__A2__native__full | +6.14 [+5.16; +7.13] | 585 / 264 |
| SR__A2__native__fusion - LR4__A0__native__full | +7.39 [+6.28; +8.51] | 788 / 363 |
| SR__A0__native__full - LR4__A2__native__full | +2.31 [+1.22; +3.42] | 616 / 519 |
| SR__A0__fair576__fusion - LR4__A0__fair576__full | +6.47 [+5.41; +7.54] | 649 / 302 |

## Interactions

| contrast | delta pp [95% CI] |
|---|---|
| A0 fair576: SR gain in crop minus SR gain in full | -0.60 [-1.83; +0.63] |
| A0 fair576: SR gain in fusion minus SR gain in full | +0.49 [-0.63; +1.65] |
| A0 native: SR gain in crop minus SR gain in full | +1.09 [-0.10; +2.25] |
| A0 native: SR gain in fusion minus SR gain in full | -0.08 [-0.94; +0.76] |
| A2 fair576: SR gain in crop minus SR gain in full | -0.46 [-1.69; +0.74] |
| A2 fair576: SR gain in fusion minus SR gain in full | +0.25 [-0.88; +1.36] |
| A2 native: SR gain in crop minus SR gain in full | -0.64 [-1.75; +0.48] |
| A2 native: SR gain in fusion minus SR gain in full | -1.14 [-1.93; -0.35] |

## By answer-text height (TextOCR, original pixels)

- grounded_all (n = 3517): SR__A0__native__full - LR4__A0__native__full: +4.23 [+3.03; +5.53]; SR__A2__native__full - LR4__A2__native__full: +5.74 [+4.58; +6.95]; SR__A2__native__fusion - LR4__A2__native__fusion: +4.59 [+3.46; +5.79]
- h0-8 (n = 16): SR__A0__native__full - LR4__A0__native__full: +10.62 [-13.33; +32.00]; SR__A2__native__full - LR4__A2__native__full: +6.25 [-13.33; +26.67]; SR__A2__native__fusion - LR4__A2__native__fusion: +6.25 [-13.33; +26.67]
- h8-12 (n = 148): SR__A0__native__full - LR4__A0__native__full: +1.55 [-3.95; +7.38]; SR__A2__native__full - LR4__A2__native__full: +3.72 [-2.60; +10.28]; SR__A2__native__fusion - LR4__A2__native__fusion: +0.74 [-4.97; +6.98]
- h12-16 (n = 315): SR__A0__native__full - LR4__A0__native__full: +4.67 [-0.22; +9.84]; SR__A2__native__full - LR4__A2__native__full: +6.73 [+2.02; +11.89]; SR__A2__native__fusion - LR4__A2__native__fusion: +5.65 [+0.86; +10.74]
- h16-24 (n = 746): SR__A0__native__full - LR4__A0__native__full: +3.43 [+0.24; +6.66]; SR__A2__native__full - LR4__A2__native__full: +5.15 [+2.17; +8.33]; SR__A2__native__fusion - LR4__A2__native__fusion: +4.64 [+1.74; +7.83]
- h24-40 (n = 936): SR__A0__native__full - LR4__A0__native__full: +7.53 [+5.13; +9.95]; SR__A2__native__full - LR4__A2__native__full: +8.17 [+5.81; +10.62]; SR__A2__native__fusion - LR4__A2__native__fusion: +6.65 [+4.34; +9.01]
- h40+ (n = 1356): SR__A0__native__full - LR4__A0__native__full: +2.49 [+0.84; +4.01]; SR__A2__native__full - LR4__A2__native__full: +4.36 [+2.92; +5.85]; SR__A2__native__fusion - LR4__A2__native__fusion: +3.31 [+2.03; +4.64]
- ungrounded:low_agreement (n = 142): SR__A0__native__full - LR4__A0__native__full: +0.77 [-3.43; +4.93]; SR__A2__native__full - LR4__A2__native__full: +1.34 [-2.31; +4.75]; SR__A2__native__fusion - LR4__A2__native__fusion: +2.96 [-0.63; +6.76]
- ungrounded:no_ocr_image (n = 59): SR__A0__native__full - LR4__A0__native__full: +5.25 [-3.33; +14.64]; SR__A2__native__full - LR4__A2__native__full: +6.95 [-1.41; +16.30]; SR__A2__native__fusion - LR4__A2__native__fusion: +2.03 [-4.15; +9.09]
- ungrounded:not_in_ocr (n = 1282): SR__A0__native__full - LR4__A0__native__full: +1.96 [-0.08; +3.89]; SR__A2__native__full - LR4__A2__native__full: +2.95 [+1.25; +4.62]; SR__A2__native__fusion - LR4__A2__native__fusion: +1.66 [+0.08; +3.34]
