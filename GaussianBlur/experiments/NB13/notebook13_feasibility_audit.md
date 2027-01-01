# Notebook 13 ? source and data feasibility audit (29 Nov 2026)

## Decision at the data gate
**Cell Pointer localization training does not pass on the existing locked ROI cache.** Only 250/1,200 (20.8%) QA have a unique exact TextOCR answer word fully inside a non-fallback ROI. This is an intentionally conservative *candidate label count*, not a proven correctness rate. No localization branch or GPU training was launched. FiLM without localization remains a separate candidate requiring a prespecified, adequately powered objective and validation cohort.

## Actual sources and baseline
- Frozen model: `Qwen/Qwen2.5-VL-3B-Instruct`, from `source/src/qwen_wrap.py`. Vision parameters FP32, language parameters FP16, all `requires_grad=False`; vision output clamped before FP16 cast. Qwen's own visual/LLM computation, image-token scatter and M-RoPE remain intact in `EnhancedROIHook`.
- 32 vision blocks; tapped blocks (7,15,23,31); project uses merged row-major ROI tokens of shape `(h*w,2048)`, level tensors `(h*w,5120)`. Patch size 14, spatial merge 2, so a merged token corresponds to a 28?28 cell **in the resized ROI**, with variable h,w. Window reordering in `qwen_wrap.regroup_level` is required before treating levels as spatial.
- `Enhancer` in `source/src/enhancer.py`: four normalized level projections plus post-token projection into 512 channels, local depthwise 3?3 conv, MLP and 2048-dimensional residual. Per-token relative residual cap 0.5. `EnhancedROIHook` modifies only ROI tokens after vision merger and before LLM image-token scatter; global tokens are untouched. The inference prompt has global image, ROI image and question. ROI is resized by `fit_roi_crop` with Qwen smart-resize to multiples of 28, min 256 and max 512 merged tokens; it is not padded to a fixed square.
- ROI comes from frozen **Qwen grounding fallback**, not a reproducible Vision-RL? checkpoint (`roi_gen.py` explicitly says the original Vision-RL? Qwen checkpoint is unavailable). Cache prompt, source hashes and coordinate convention are in NB07 `training_roi_manifest.json`. 1,185 real and 15 full-image fallback training ROIs.
- Exact baseline: NB06 `no_psu/best.pt`, SHA-256 `57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54`, size 148 MiB, checkpoint `arm=no_psu`, `step=300`, `config_hash=8f6e2cb52947fb61`, contains `modules.enhancer` (27 tensors), no PSU module. NB07's same-session reference accuracy is **69.27%** on 1,000 questions, blurred raw 68.03%; its joint training did not improve over the reference. Reuse checkpoint weights, not optimizer state.
- Existing OCR loss: teacher-forced Qwen token CE on blurred TextOCR word crops through frozen Qwen plus trainable Enhancer (`train_llm.micro_loss`); `RecognitionHead` CTC is a separate recognition/evaluation head. Existing VQA train code uses answer CE with global+ROI prompt. A question-dependent module cannot learn from OCR-only crops without a question input; a defensible FiLM experiment therefore needs an explicit VQA or paired-question objective, not an implicit OCR-only loss.

## Question representation options
| Option | Feasibility | Cost/risk |
|---|---|---|
| A. Frozen Qwen token embeddings of question text | Feasible via frozen input embedding lookup and masked mean/pooling, computed before visual forward | No extra full LLM pass; tokenizer boundary and prompt special tokens must be tested. Preferred if FiLM is eventually trained. |
| B. Frozen Qwen hidden states | Possible only with an extra text pass or altered ordering | Extra LM memory/time; not approved without measurement. |
| C. Separate small encoder | Feasible technically | Additional trainable capacity and confounding; needs parameter-matched control. |
| D. Current pipeline hidden states | Not available before the visual hook | Current Qwen forward consumes visual tokens before producing question-context hidden states; circular as a conditioning source. |

## Data counts and matching rule
Audited exact on-disk JSON and NB07 locked manifests with `audit/data_audit.py`. NFKC Unicode, casefold and whitespace collapse define strict equality. A separate punctuation-stripped comparison is counted but never used as a positive label. The 1,200 manifest's stored `target` is used; the full 34,602-QA audit uses most frequent normalized annotator answer. These are *string* matches, not semantic or visual correctness judgments. Partial-only is a diagnostic; no fuzzy localization target is generated.

| Quantity | Full TextVQA train | Existing 1,200 ROI cohort |
|---|---:|---:|
| Questions / distinct images | 34,602 / 21,953 | 1,200 / 1,200 |
| Image present in TextOCR train | 34,331 | 1,188 |
| At least one exact word match | 16,375 | 569 |
| Exactly one exact word match | 12,780 | 434 |
| More than one exact word match | 3,595 | 135 |
| Only punctuation-relaxed match | 1,239 | 36 |
| Partial diagnostic only | 8,934 | 317 |
| Neither exact, relaxed nor partial | 8,071 | 280 |
| Multiword answers | 10,163 | 359 |
| Numeric answers | 7,972 | 281 |
| Punctuation/special-character answers | 3,653 | 100 |

In the 1,200 ROI cohort, 319 questions have at least one exact-match word box fully inside the expanded ROI, 135 have an exact box clipped, and 208 have an exact box outside. These categories overlap when a word occurs more than once. **250** have exactly one exact-match box fully inside a non-fallback ROI, the provisional conservative target pool. Multiword answers are undercounted by a single-word exact-match rule; they require ordered, spatially coherent phrase matching and ambiguity review before supervision. The normalized full-train count of 12,780 is not immediately usable with the locked 1,200 ROI cache.

## ROI and polygon-to-token checks
`audit/geometry_check.py` checked all 1,200 manifest entries: zero question-to-image mismatches, zero original or expanded boxes outside image dimensions, 15 fallback images. The cache and its 20% expansion were not regenerated or changed. `audit/polygon_gallery.py` produced five visual examples (inside, clipped, outside, duplicate answer, unmatched) in `audit/polygon_token_mapping_gallery.png` and metadata JSON. Projection is: original TextOCR polygon coordinates ? subtract **expanded** crop origin ? scale by actual rounded crop width/height to smart-resized ROI ? 28-pixel merged grid. No square-grid assumption. The gallery's magenta cells use polygon bounding-box intersection as an *illustrative approximation*, not a validated pixel-exact mask. The actual offline Qwen processor was run on five representative samples (`audit/processor_grid_validation.json`); all five ROI `image_grid_thw` values matched the projected non-square h?w. This CPU check does not validate all 1,200 ROIs, polygon rasterization against the true patch receptive field, or localization-label correctness. Therefore the polygon-to-token mapping gate remains open and localization loss cannot be enabled.

## Leakage and evaluation status
The 1,200 ROI train questions and images have zero overlap with NB07's locked 1,000-question evaluation manifest; full TextVQA train also has zero image overlap with that evaluation set. The evaluation manifest explicitly says `results_seen=true` and has been reused by NB07?11, so it is **retrospective development**, not untouched confirmation. An independent holdout/image-level separation for Notebook 13 has not been locked. TextOCR train and TextVQA train share many images by dataset design; that is legitimate training exposure, not evaluation independence. Do not call prior recognition sets independent without checking each manifest's image IDs.

## Compute, prior experiments and unresolved items
The server login node reports 62 GiB RAM (58 GiB available), shared NFS 74 TiB free; NFS free space is **not** a verified per-user quota. `nvidia-smi` does not work on login. Slurm shows a running NB12 job on one H200 `gpu:2g.35gb` MIG slice with 8 CPUs and 64 GiB RAM. Notebook 11 finished: B/C/D KD variants did not establish a positive paired TextVQA difference from A. Notebook 12 was still training during this audit; no result inferred. No Notebook 13 GPU allocation or training was made.

To clear the gate: expand question?ROI coverage without changing evaluation ROI; review ambiguous matches and phrase matching; verify actual Qwen token geometry/polygon rasterization against `image_grid_thw`; establish an image-disjoint validation/confirmation split and power calculation; measure FiLM/VQA training memory and objective on one consolidated job. Until then, the current data support geometry analysis and a design document, not a valid Cell Pointer efficacy comparison.
