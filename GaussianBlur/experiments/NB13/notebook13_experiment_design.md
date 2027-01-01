# Notebook 13 ? experiment design and gate decision

**Status 29 Nov 2026: design only; implementation/training blocked by the stated data gate.** The existing 1,200 question ROI cohort yields only 250 conservative unique, exact, fully retained answer-word targets. More importantly, processor token geometry has only five CPU checks; target mask correctness and full-cohort geometry have not been validated, and the 1,000-question evaluation cohort has been repeatedly viewed. No Notebook 13 accuracy result exists.

## Research question and candidate decision
Can question-guided post-encoder modulation improve blurred TextVQA over the frozen NB06 no-PSU Enhancer? The paper-supported minimal test is FiLM, with parameter-matched question-blind control. Cell Pointer-derived localization, residual gating, and FiLM+pointer remain conditional on a reliable localization-label gate. CAVE is not implemented because its literal method adapts vision weights and its full method/code were not verified.

| Branch | Decision | Reason |
|---|---|---|
| A: NB06 step-300 no-PSU | Preserve as historical reference; no retraining | Exact checkpoint verified, SHA in feasibility audit. |
| B: FiLM | Design candidate, no training yet | FiLM Eq. 1?2 supports channel modulation; needs explicit question-driven objective and independent validation. |
| C: sigmoid Cell Pointer auxiliary | Gate fails | Only 250 conservative provisional labels and processor geometry validated on only five examples. No labels for unmatched cases; do not treat them as negatives. |
| D: pointer residual gate | Gate fails | Requires C plus evidence that predicted map is calibrated enough to affect residual safely. |
| E: FiLM + pointer | Gate fails | Inherits C/D label and mapping risks. |
| F: parameter-matched question-blind FiLM control | Design candidate, no training yet | Needed to separate conditioning effect from parameter count and additional updates. |

## Proposed architecture after gate clearance

```mermaid
flowchart LR
  I[Blurred full image] --> V[Frozen Qwen vision]
  R[Locked Qwen-grounded ROI crop] --> V
  Q[Question text] --> P[Frozen Qwen token embedding lookup and pooling]
  V --> T[ROI merged tokens and 4 level features]
  P --> F[Small FiLM gamma/beta generator]
  T --> E[Existing 512-channel Enhancer hidden state]
  F --> E
  E --> D[Residual delta with existing per-token cap]
  D --> L[Frozen Qwen LLM, unchanged visual token count]
  V --> L
  Q --> L
```

FiLM would act after the sum of normalized level/post projections and before the local depthwise conv. Initialize gamma=1, beta=0 so the loaded NB06 Enhancer is exactly preserved at step 0. Only the new FiLM generator and (if prespecified) the existing Enhancer are trainable. Frozen Qwen token embeddings pool only question tokens, not image placeholders, answer tokens or evaluation labels. The parameter-matched F uses an equally sized generator fed a constant learned/zero question vector. Both branches start from the same NB06 weights, fresh optimizer states, same update budget, random seed, sample order, ROI and token count. A remains a historical fixed reference; **B vs F** is the causal conditioning comparison. A B/F win over historical A alone is confounded by continued optimization.

## Loss and evaluation gates
- Current OCR-only CE cannot train question dependence because its samples contain no question. A VQA answer CE objective could train B/F, but NB07 joint OCR+VQA produced no clear gain and its 1,200 VQA examples are small. Do not silently add CE weights or localization loss. Predefine one objective and training-only calibration of any OCR/VQA balance before a run.
- For C/D/E, construct targets only from unique, verified answer regions. Mask loss for absent/ambiguous answers. Use independent sigmoid per cell and BCE, as in Cell Pointer Eq. 3, without introducing OCR at inference. Validate multiple-cell answer maps and actual `image_grid_thw` for each ROI. Loss scale/gradients and a training-only calibration subset must be measured before freezing lambda; no test-set tuning.
- Reserve image-disjoint train, development, confirmation partitions before new ROI generation. Existing 1,000 questions are retrospective development; do not call them untouched confirmation. Keep radius 2, locked evaluation ROI and inference configuration; use paired question IDs and paired bootstrap with multiplicity adjustment for multiple branches. Report soft accuracy, CER, word accuracy, latency, memory, training time, parameter counts, improved/worsened/unchanged and localization metrics only for branches with valid labels. Do not infer equivalence from an interval containing zero.
- Qualitative gallery must show source image, ROI, TextOCR polygon, target/predicted map, answer changes and errors where localization appears right but reasoning fails. Labels/answers may appear only in offline evaluation, never in inference input.

## Conditions required before implementation/training
1. Expand training question?ROI coverage or justify sample size with a power/learning-curve analysis, without touching old cache or evaluation ROI.
2. Review a stratified sample of exact, ambiguous, clipped, multiword and unmatched answer matches; define phrase matching, punctuation and number rules in advance. A string match alone is not ground truth localization.
3. Verify polygon projection against actual Qwen processor `image_grid_thw`, crop rounding, dynamic h?w token ordering and merger; test representative non-square grids and edge cases.
4. Lock an image-disjoint validation and unseen confirmation set, with exposure audit against NB03?12. Account for the already viewed 1,000-question cohort.
5. Measure VRAM/time for the exact FiLM implementation on an available H200 MIG 35 GiB slice in one consolidated job; Notebook 12 presently occupies a slice. Keep all new files, logs and checkpoints within `/datastore/dungmt/textvqa/Danh/`.
6. Before any optimizer update, assert frozen vision/LLM, zero PSU involvement, input-only question embedding, no answer/OCR transcript in inference, identical visual token counts, exact baseline SHA and independent optimizer reset.

## Deliverable gate
A complete training notebook and final results report cannot be truthfully produced under the current audit status. Creating a notebook that quietly trains C/D/E would violate the user's rule not to train on untrustworthy localization labels. The audit scripts, counts, geometry validation, visual projection examples and the three Phase 1?3 documents are preserved under this project directory. Notebook implementation can proceed after the above gates; no GPU job was submitted for Notebook 13.

# Approved implementation correction (29 Nov 2026)
The user explicitly removed Cell Pointer and its localization loss from Notebook 13 and authorized a FiLM-versus-parameter-matched-control GPU experiment. Earlier localization gate does not apply to this revised experiment. No 250 candidate labels are used.

A is the unchanged NB06 no-PSU best checkpoint, step 300. B and C each load and freeze that Enhancer, then train only an exactly equal 2,102,272-parameter LayerNorm plus 2048?1024 FiLM affine generator at the same 512-channel integration point. B's generator receives the mean of frozen Qwen input embeddings for **question text only**. C's receives the mean of ROI post-merger visual tokens, giving a strong image-conditioned control with identical generator shape and capacity. Both are identity at initialization. Qwen vision/LLM, original Enhancer weights, ROI, token geometry, residual connection, max-relative-update cap, and PSU-off state remain unchanged. Qwen hidden states are not used; question embedding requires no extra full LLM pass.

OCR-only crops have no question, so OCR CE alone would train no question dependence. Therefore B/C use the existing Notebook 07 joint objective `0.5 * mean OCR CE + 0.5 * mean VQA CE`, four OCR and four VQA microbatches/update. This is a **mechanistic necessity** for conditioning, not a claim that NB07 joint training improved TextVQA. The weights, AdamW LR 1e-4, weight decay 0.01, warmup 50, seed 1313, 800 updates, and sample order are locked for both arms. The original NB06 baseline is never retrained. The 1,200 cached VQA train questions are divided into 1,100 train and 100 held-out validation, image-disjoint within this continuation; validation images are removed from the OCR continuation pool. The NB06 pretrained baseline itself may have previously seen those images under OCR training, so this is a held-out **VQA-answer** validation for the continuation, not globally unseen image validation. Best checkpoint uses held-out VQA teacher-forced CE every 100 updates, never the 1,000-question evaluation accuracy.

Primary comparisons: B?A, C?A and B?C on the same retrospective 1,000 questions. B?C isolates question information against equal-capacity image-conditioned adaptation; B/C vs A also include 800 additional updates, so their differences from A alone do not isolate conditioning. Fixed 200 TextOCR crops measure recognition retention. Paired bootstrap intervals and Holm correction cover all three comparisons. Question shuffle changes only B's FiLM input; the LLM still receives the original question. A finding on this previously viewed cohort remains retrospective.

The single Slurm script `nb13.slurm` runs CPU/GPU preflight, then sequential B/C training, matched evaluation and CPU postprocessing; each branch has its own atomic last/best/milestone checkpoints and logs. `configs/run_lock.json` hashes source, manifests and checkpoint; resume rejects a hash mismatch. All experiment outputs are under this Danh directory.

## Post-result interpretation correction
The actual OCR batches supplied a zero question condition to B and image-pooled conditioning to C. Consequently B-C does not isolate question information despite equal parameter counts and updates. A future clean conditioning ablation should align conditional-input exposure, for example by training both adapters on the same question-bearing VQA batches only and treating OCR as an evaluation outcome. This is a proposed next test, not a result from Notebook 13.
