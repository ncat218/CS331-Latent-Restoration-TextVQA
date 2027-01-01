# Notebook 05 results

Checkpoint step 300; config hash `8f6e2cb52947fb61`. Development: 300 images; confirmation: 828 images.

## Recognition development

| Scale | Capped macro CER | Word accuracy | CE |
|---:|---:|---:|---:|
| 0.00 | 0.6522 | 0.3235 | 3.3180 |
| 0.25 | 0.6317 | 0.3235 | 3.2304 |
| 0.50 | 0.6354 | 0.3275 | 3.1405 |
| 0.75 | 0.6304 | 0.3020 | 3.0690 |
| 1.00 | 0.6106 | 0.3353 | 3.0263 |

## TextVQA development

| Scale | Accuracy |
|---:|---:|
| 0.00 | 71.10% |
| 0.25 | 71.47% |
| 0.50 | 71.20% |
| 0.75 | 72.17% |
| 1.00 | 71.27% |

Locked selection: `0.75`. max development TextVQA accuracy among scales retaining >=50% original capped-macro-CER gain; within 0.2 pp choose smaller scale

## Independent confirmation

| Scale | Accuracy |
|---:|---:|
| 0.00 | 66.98% |
| 0.75 | 67.79% |
| 1.00 | 68.01% |
- original_minus_baseline: +1.03 pp; image-cluster CI95 [-0.27, +2.27] pp; improved/worsened/unchanged 24/18/786.
- selected_minus_baseline: +0.81 pp; image-cluster CI95 [-0.25, +1.90] pp; improved/worsened/unchanged 19/15/794.
- selected_minus_original: -0.22 pp; image-cluster CI95 [-0.93, +0.50] pp; improved/worsened/unchanged 4/6/818.

## Answers to the research questions

1. CER at scale 0 versus 1: 0.6522 versus 0.6106; see the full table for smaller scales.
2. Selected scale retains recognition gain: True.
3. Highest exploratory development accuracy: scale 0.75; predeclared selected scale: 0.75.
4. Confirmation selected-minus-original: -0.22 pp (CI95 [-0.00929951690821256, 0.004951690821256038])
5. Worsened counts (selected versus original against baseline): 15 versus 18.
6. Development-level correlation of mean residual ratio with TextVQA accuracy across five scales: 0.382; descriptive, not causal.
7. Prefer residual-control training only if confirmation selected-minus-original CI supports a gain while recognition remains improved; otherwise test PSU contribution next.

Feature similarity to clean is descriptive. The cap is per token before the additional scale. No confirmation retuning, training, or PSU inference was performed.
