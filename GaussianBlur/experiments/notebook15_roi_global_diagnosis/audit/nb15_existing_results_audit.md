# Notebook 15 existing results audit (before new GPU outcomes)

## Available results

Notebook 01 Kaggle T4 has 1,000 predictions each for clean global only (78.72%), blurred global only (66.43%) and blurred global plus ROI (66.44%). Its manifest question-ID SHA256 is `45d7862222bd6425a46a3eaae181b68b36544840ec2396c7d3b66381c60310c5`; its question/image mapping SHA256 is `5c84cff754eba12e2975f8f21d9850caeb5fb765c593be2272c9c885587bd376`. The current NB14 manifest hashes are `b259bf96e82317de7bc6a06f659b976a14d6596ef157ff5e71da2a0e1c8196dd` and `962abcd9cfd648264b6bcca48a6e69232a376ba0f2c64a0d8b99e1e264fe37d3`. Thus NB01 is a different cohort and cannot be paired with NB14. NB01 also has about 935 global tokens and 1219 two-image tokens on average, not the proposed 576 budget. Its 18 full-image fallback cases differ from the 20 cases in the current manifest.

Notebook 14's 5,000 predictions on the current 1,000 questions are complete. O00 68.02%, R1 69.20%, O01 72.96%, O10 79.59%, O11 78.79%. However actual token counts vary by image; an observed O00 example has 888 global + 280 ROI tokens, and common totals exceed 1,000. These predictions cannot serve as fixed 576-token B arms. Their paired outcomes are useful for diagnostic gallery strata only.

Notebook 06 checkpoint `no_psu/best.pt` at step 300, SHA256 `57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54`, is the frozen reference. It contains Enhancer only, no PSU. The current 1,000-question ROI cache uses Qwen zero-shot grounding fallback. The NB14 manifest has 980 real ROI and 20 full-image fallback cases. The prompt's ?18 fallback? belongs to the old NB01 cohort and must not replace the observed current count. Clean images are read from the dataset; Gaussian blur is applied globally before cropping. No validated preprocessed clean/blur tensor cache with the new geometry exists.

## New fixed-token diagnostic

None of B1?B14 or C35/C50 has a compatible complete prediction file. All must be run. A new fixed-size **letterbox** preprocessing protocol uses 672?672 pixels for 576 merged tokens and 504?448 pixels for 288 merged tokens. It preserves aspect ratio with neutral gray padding; all arms of a token allocation use the same geometry. This is a diagnostic preprocessing change from NB01/NB14, so results cannot be presented as direct replication of their accuracy. The single-image branches retain the inherited single-image prompt; fusion branches retain the inherited two-image ROI hint. This prompt-format difference is a limitation of the branch contribution estimate.

The user-prescribed primary comparisons and nine-test Holm family are locked in `config/experiment_config.json`. Soft accuracy and paired image-cluster bootstrap use the same 1,000 historical questions; they are retrospective, not independent confirmation.
