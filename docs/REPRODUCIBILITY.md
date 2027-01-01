# Reproducibility and runtime boundaries

## Reader

Pinned Qwen model: Qwen/Qwen2.5-VL-3B-Instruct, revision 66285546d2b821cf421d4f5eb2576359d3770cd3. Download that complete Hugging Face snapshot into the configured hf_hub. The wrapper checks Transformers 4.57.6 and implementation hash f5051523300145f66de080765c06bd8080350c15692c096d2c38e73fe9d03099. Its guard is intentional. Match the recorded source instead of disabling it.

The Workflow A historical environment records Python 3.10.22, torch 2.14.1+cu130, torchvision 0.29.1+cu130, Pillow 11.3.0, NumPy 2.2.6, tokenizers 0.22.2, safetensors 0.7.0 and huggingface-hub 0.36.0. Availability of these exact builds outside the original HPC is not guaranteed. Reader requirements do not install a CUDA driver or silently replace this provenance. The Workflow B notebooks have their own runtime evidence; full original NB06 environment fingerprint is not confirmed. Shared demo precision/prompt is not identical to all historical benchmarks.

## Crop selector

Run the selector separately from the reader when dependency versions differ. The recorded Vision-RL² model is YuhengSSS/VisionRL2-Qwen2.5-VL-7B at revision 47d656abd90a837d902d296c4f986ca6acc7415d. Its upstream source is YuHengsss/VisionRL2 at 2141e48cf57f374ae63f0a862ecdd3c3185cc2a5. Processor Qwen/Qwen2.5-VL-7B-Instruct is pinned to cc594898137f460bfe9f0759e9844b3ce807cfb5. The selector requirements use Transformers 4.51.3. Original manifests/results also distinguish earlier SD-RPN 3B and SD-RPN 7B trials; do not call every selector Vision-RL².

## Data and splits

Obtain TextVQA/TextOCR from their official distributors. Point configs/paths.local.json to the local roots. The repository ships manifest metadata where available, not the image dataset. Workflow A run.json includes the split digests. Workflow B's NB14 demo fixture has 1,000 entries; notebook18b ships its matched manifests. Do not compare aggregate accuracies across unequal cohorts as if paired. Official TextVQA test has no local ground truth; the official validation split was the final evaluation cohort used here.

Use the exact archived scorer/normalization. TextVQA soft accuracy is not simply a binary majority vote. CI is paired image-cluster bootstrap when recorded; it measures evaluation sampling uncertainty and does not replace repeated training seeds. Preserve individual prediction files externally to recompute CI; not every raw prediction artifact is bundled.

## Historical versus portable source

Snapshots are copied from source roots referenced by run/binding metadata. Multiple versions are intentional. Source hash matches are enumerated in SOURCE_HASH_AUDIT.json. A matching individual file is not proof that an entire directory was the historical training checkout. 11305 run.json has source=null; its exact full launch-time checkout cannot be certified from that field. The exported core, checkpoint-compatible architecture, recipe and later source locks are retained without claiming perfect original checkout recovery.

Original HPC/Kaggle paths remain inside frozen source and provenance metadata. Top-level helpers use configs/paths.local.json. Historical Slurm and notebooks need an external working copy with adapted data, environment and output paths. No historical job is resubmitted by this export. Shell launchers under branch slurm/ are manual examples only.

## Timing and FLOPs

Accuracy, native/fair token budget, p50/p95, module-only versus end-to-end latency, selector, warmup, decode length and profiler coverage must be read together. The published T01 protocol includes matched Qwen/S1b/SwinIR controls; T02 has a separate completed recovery. Do not sum median stage latencies to fabricate a pipeline median. FLOP operator coverage may be incomplete; retain the original measurement metadata and limitations.
