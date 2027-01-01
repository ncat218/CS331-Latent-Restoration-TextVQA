# Notebook 03 evaluation report

Checkpoint: step 300, hash `8f6e2cb52947fb61`. Independent recognition: 200 TextOCR val crops, one per image, disjoint from 02b train/holdout and TextVQA cohort.

## Recognition

| System | Corpus CER | Uncapped macro CER | Capped macro CER | Word accuracy | Teacher-forced CE |
|---|---:|---:|---:|---:|---:|
| raw | 1.1195 | 2.9430 | 0.6713 | 0.2631 | 3.4226 |
| enhanced | 0.7211 | 0.7543 | 0.6144 | 0.2759 | 3.1200 |
| clean | 0.5308 | 0.9120 | 0.4105 | 0.6501 | 1.7447 |

Paired enhanced−raw capped macro CER: -0.0569, CI95 [-0.0867, -0.0293].

## Features

Residual cap is per token. Token cap fraction: 0.913; crop with any capped token: 1.000. Group diagnostics: `recognition_feature_groups.json`. Distance to clean is descriptive.

## TextVQA

C: 66.44%; D: 67.33%; paired D−C: +0.89 pp, CI95 [-0.26, +2.09] pp. Improved/worsened/unchanged: 31/23/946. Mean latency C/D: 3.28/3.21 s. Peak GPU C/D (this session): 9.485892608/9.502948352 GB; None means fully resumed without new inference.

Changed answers require manual visual labels in `changed_answers_review.json`. The original 02b_v2 best checkpoint was selected on its 150-crop holdout, and Gate_0b changed metric after viewing the original result. This run does not select a checkpoint or scale using TextVQA.
