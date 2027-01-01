# Blur r=2 ROI pipeline cost

Historical manifest sampled for cost only; not an independent VQA accuracy result.
Images measured: 100; warmup images: 5; FLOP images: 12.
Grounding fallback images: 3.
Qwen predicts ROI once per image; Raw and NB06 reuse the same bbox.
full_pipeline_composed_s adds the measured common stage and an independent answer stage for each arm.

## Latency (seconds, synchronized stage sum; model loading and network excluded)

| Stage | Raw p50 | Raw p95 | NB06 p50 | NB06 p95 |
|---|---:|---:|---:|---:|
| image_load_s | 0.0103 | 0.0193 | 0.0103 | 0.0193 |
| blur_s | 0.0178 | 0.0250 | 0.0178 | 0.0250 |
| ground_preprocess_s | 0.0238 | 0.0269 | 0.0238 | 0.0269 |
| ground_model_s | 0.9379 | 1.8529 | 0.9379 | 1.8529 |
| bbox_map_s | 0.0003 | 0.0003 | 0.0003 | 0.0003 |
| common_total_s | 0.9904 | 1.9079 | 0.9904 | 1.9079 |
| crop_resize_s | 0.0016 | 0.0027 | 0.0016 | 0.0027 |
| answer_preprocess_s | 0.0270 | 0.0310 | 0.0271 | 0.0322 |
| vision_enhancer_s | 0.1973 | 0.2340 | 0.2000 | 0.2356 |
| answer_generate_s | 0.1165 | 0.2881 | 0.1116 | 0.2535 |
| answer_total_s | 0.3392 | 0.5219 | 0.3416 | 0.4774 |
| full_pipeline_composed_s | 1.3466 | 2.3802 | 1.3524 | 2.2876 |

## Workload and GPU memory

| Metric | Raw p50 | Raw p95 | NB06 p50 | NB06 p95 |
|---|---:|---:|---:|---:|
| visual_tokens | 1205.50 | 1285.05 | 1205.50 | 1285.05 |
| grounding_output_tokens | 44.00 | 64.00 | 44.00 | 64.00 |
| answer_output_tokens | 3.00 | 7.00 | 3.00 | 7.00 |
| peak_allocated_gb | 8.02 | 8.03 | 8.05 | 8.07 |

## Registered PyTorch FLOPs (GFLOPs; separate profiling pass)

| Stage | Raw n | Raw p50 | NB06 n | NB06 p50 |
|---|---:|---:|---:|---:|
| grounding_registered_flops | 12 | 10827.469 | 12 | 10827.469 |
| vision_and_enhancer_registered_flops | 12 | 6505.739 | 12 | 6512.858 |
| enhancer_only_registered_flops | 12 | 0.000 | 12 | 7.054 |
| answer_generate_registered_flops | 12 | 7430.360 | 12 | 7427.093 |
| total_registered_flops | 12 | 25176.629 | 12 | 25180.480 |

FLOP profile failures: 0; details in flops_failures.json.
FLOPs omit PIL Blur, resize/crop, tokenizer, CPU bbox mapping and unsupported operators.
Enhancer-only FLOPs are included within vision-and-enhancer FLOPs and must not be added twice.
Qwen output length varies by case and arm; see token counts in row-level CSV files.
FLOP profiling re-runs grounding, then evaluates the answer on the bbox locked during latency measurement.
grounding_profile_box_matches_locked records whether that extra grounding run proposed the same bbox.
A fallback case uses the full image, so NB06 enhancer is not applied.
Checkpoint, source hashes, prompt and software versions are in metadata.json.
