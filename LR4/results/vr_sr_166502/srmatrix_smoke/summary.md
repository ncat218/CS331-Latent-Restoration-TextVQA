# SR matrix: 3 images, 5 questions

| arm | accuracy | tokens | fallbacks | pipeline p50 ms (approx) |
|---|---:|---:|---:|---:|
| LR4__A0__fair576__full | 66.00 | 576 | 0 | 205 |
| LR4__A0__fair576__crop | 80.00 | 576 | 0 | 358 |
| LR4__A0__fair576__fusion | 60.00 | 576 | 0 | 372 |
| LR4__A0__native__full | 80.00 | 999 | 0 | 339 |
| LR4__A0__native__crop | 60.00 | 582 | 0 | 560 |
| LR4__A0__native__fusion | 80.00 | 1581 | 0 | 689 |
| LR4__A2__fair576__full | 80.00 | 576 | 0 | 182 |
| LR4__A2__fair576__crop | 92.00 | 576 | 0 | 366 |
| LR4__A2__fair576__fusion | 60.00 | 576 | 0 | 365 |
| LR4__A2__native__full | 80.00 | 999 | 0 | 270 |
| LR4__A2__native__crop | 60.00 | 582 | 0 | 412 |
| LR4__A2__native__fusion | 80.00 | 1581 | 0 | 579 |
| SR__A0__fair576__full | 66.00 | 576 | 0 | 526 |
| SR__A0__fair576__crop | 80.00 | 576 | 0 | 680 |
| SR__A0__fair576__fusion | 80.00 | 576 | 0 | 681 |
| SR__A0__native__full | 80.00 | 999 | 0 | 612 |
| SR__A0__native__crop | 80.00 | 582 | 0 | 755 |
| SR__A0__native__fusion | 80.00 | 1581 | 0 | 959 |
| SR__A2__fair576__full | 92.00 | 576 | 0 | 505 |
| SR__A2__fair576__crop | 80.00 | 576 | 0 | 702 |
| SR__A2__fair576__fusion | 92.00 | 576 | 0 | 691 |
| SR__A2__native__full | 92.00 | 999 | 0 | 595 |
| SR__A2__native__crop | 92.00 | 582 | 0 | 771 |
| SR__A2__native__fusion | 92.00 | 1581 | 0 | 979 |

## SR minus LR4

| contrast | delta pp [95% CI] | up / down |
|---|---|---|
| SR__A0__fair576__full - LR4__A0__fair576__full | +0.00 [+0.00; +0.00] | 0 / 0 |
| SR__A0__fair576__crop - LR4__A0__fair576__crop | +0.00 [+0.00; +0.00] | 0 / 0 |
| SR__A0__fair576__fusion - LR4__A0__fair576__fusion | +20.00 [+0.00; +50.00] | 1 / 0 |
| SR__A0__native__full - LR4__A0__native__full | +0.00 [+0.00; +0.00] | 0 / 0 |
| SR__A0__native__crop - LR4__A0__native__crop | +20.00 [+0.00; +50.00] | 1 / 0 |
| SR__A0__native__fusion - LR4__A0__native__fusion | +0.00 [+0.00; +0.00] | 0 / 0 |
| SR__A2__fair576__full - LR4__A2__fair576__full | +12.00 [+0.00; +60.00] | 1 / 0 |
| SR__A2__fair576__crop - LR4__A2__fair576__crop | -12.00 [-60.00; +0.00] | 0 / 1 |
| SR__A2__fair576__fusion - LR4__A2__fair576__fusion | +32.00 [+0.00; +60.00] | 2 / 0 |
| SR__A2__native__full - LR4__A2__native__full | +12.00 [+0.00; +60.00] | 1 / 0 |
| SR__A2__native__crop - LR4__A2__native__crop | +32.00 [+0.00; +60.00] | 2 / 0 |
| SR__A2__native__fusion - LR4__A2__native__fusion | +12.00 [+0.00; +60.00] | 1 / 0 |

## Layouts

| contrast | delta pp [95% CI] | up / down |
|---|---|---|
| LR4__A0__fair576__crop - LR4__A0__fair576__full | +14.00 [+0.00; +35.00] | 1 / 0 |
| LR4__A0__fair576__fusion - LR4__A0__fair576__full | -6.00 [-15.00; +0.00] | 0 / 1 |
| LR4__A0__fair576__fusion - LR4__A0__fair576__crop | -20.00 [-50.00; +0.00] | 0 / 1 |
| LR4__A0__native__crop - LR4__A0__native__full | -20.00 [-50.00; +0.00] | 0 / 1 |
| LR4__A0__native__fusion - LR4__A0__native__full | +0.00 [+0.00; +0.00] | 0 / 0 |
| LR4__A0__native__fusion - LR4__A0__native__crop | +20.00 [+0.00; +50.00] | 1 / 0 |
| LR4__A2__fair576__crop - LR4__A2__fair576__full | +12.00 [+0.00; +60.00] | 1 / 0 |
| LR4__A2__fair576__fusion - LR4__A2__fair576__full | -20.00 [-50.00; +0.00] | 0 / 1 |
| LR4__A2__fair576__fusion - LR4__A2__fair576__crop | -32.00 [-60.00; +0.00] | 0 / 2 |
| LR4__A2__native__crop - LR4__A2__native__full | -20.00 [-50.00; +0.00] | 0 / 1 |
| LR4__A2__native__fusion - LR4__A2__native__full | +0.00 [+0.00; +0.00] | 0 / 0 |
| LR4__A2__native__fusion - LR4__A2__native__crop | +20.00 [+0.00; +50.00] | 1 / 0 |
| SR__A0__fair576__crop - SR__A0__fair576__full | +14.00 [+0.00; +35.00] | 1 / 0 |
| SR__A0__fair576__fusion - SR__A0__fair576__full | +14.00 [+0.00; +35.00] | 1 / 0 |
| SR__A0__fair576__fusion - SR__A0__fair576__crop | +0.00 [+0.00; +0.00] | 0 / 0 |
| SR__A0__native__crop - SR__A0__native__full | +0.00 [+0.00; +0.00] | 0 / 0 |
| SR__A0__native__fusion - SR__A0__native__full | +0.00 [+0.00; +0.00] | 0 / 0 |
| SR__A0__native__fusion - SR__A0__native__crop | +0.00 [+0.00; +0.00] | 0 / 0 |
| SR__A2__fair576__crop - SR__A2__fair576__full | -12.00 [-60.00; +0.00] | 0 / 1 |
| SR__A2__fair576__fusion - SR__A2__fair576__full | +0.00 [+0.00; +0.00] | 0 / 0 |
| SR__A2__fair576__fusion - SR__A2__fair576__crop | +12.00 [+0.00; +60.00] | 1 / 0 |
| SR__A2__native__crop - SR__A2__native__full | +0.00 [+0.00; +0.00] | 0 / 0 |
| SR__A2__native__fusion - SR__A2__native__full | +0.00 [+0.00; +0.00] | 0 / 0 |
| SR__A2__native__fusion - SR__A2__native__crop | +0.00 [+0.00; +0.00] | 0 / 0 |

## Headline

| contrast | delta pp [95% CI] | up / down |
|---|---|---|
| SR__A0__native__fusion - LR4__A0__native__full | +0.00 [+0.00; +0.00] | 0 / 0 |
| SR__A2__native__fusion - LR4__A2__native__full | +12.00 [+0.00; +60.00] | 1 / 0 |
| SR__A2__native__fusion - LR4__A0__native__full | +12.00 [+0.00; +60.00] | 1 / 0 |
| SR__A0__native__full - LR4__A2__native__full | +0.00 [+0.00; +0.00] | 0 / 0 |
| SR__A0__fair576__fusion - LR4__A0__fair576__full | +14.00 [+0.00; +35.00] | 1 / 0 |

## Interactions

| contrast | delta pp [95% CI] |
|---|---|
| A0 fair576: SR gain in crop minus SR gain in full | +0.00 [+0.00; +0.00] |
| A0 fair576: SR gain in fusion minus SR gain in full | +20.00 [+0.00; +50.00] |
| A0 native: SR gain in crop minus SR gain in full | +20.00 [+0.00; +50.00] |
| A0 native: SR gain in fusion minus SR gain in full | +0.00 [+0.00; +0.00] |
| A2 fair576: SR gain in crop minus SR gain in full | -24.00 [-120.00; +0.00] |
| A2 fair576: SR gain in fusion minus SR gain in full | +20.00 [+0.00; +50.00] |
| A2 native: SR gain in crop minus SR gain in full | +20.00 [+0.00; +50.00] |
| A2 native: SR gain in fusion minus SR gain in full | +0.00 [+0.00; +0.00] |

## By answer-text height (TextOCR, original pixels)

- grounded_all (n = 4): SR__A0__native__full - LR4__A0__native__full: +0.00 [+0.00; +0.00]; SR__A2__native__full - LR4__A2__native__full: +0.00 [+0.00; +0.00]; SR__A2__native__fusion - LR4__A2__native__fusion: +0.00 [+0.00; +0.00]
- h12-16 (n = 2): SR__A0__native__full - LR4__A0__native__full: +0.00 [+0.00; +0.00]; SR__A2__native__full - LR4__A2__native__full: +0.00 [+0.00; +0.00]; SR__A2__native__fusion - LR4__A2__native__fusion: +0.00 [+0.00; +0.00]
- h16-24 (n = 1): SR__A0__native__full - LR4__A0__native__full: +0.00 [+0.00; +0.00]; SR__A2__native__full - LR4__A2__native__full: +0.00 [+0.00; +0.00]; SR__A2__native__fusion - LR4__A2__native__fusion: +0.00 [+0.00; +0.00]
- h24-40 (n = 1): SR__A0__native__full - LR4__A0__native__full: +0.00 [+0.00; +0.00]; SR__A2__native__full - LR4__A2__native__full: +0.00 [+0.00; +0.00]; SR__A2__native__fusion - LR4__A2__native__fusion: +0.00 [+0.00; +0.00]
- ungrounded:no_ocr_image (n = 1): SR__A0__native__full - LR4__A0__native__full: +0.00 [+0.00; +0.00]; SR__A2__native__full - LR4__A2__native__full: +60.00 [+60.00; +60.00]; SR__A2__native__fusion - LR4__A2__native__fusion: +60.00 [+60.00; +60.00]
