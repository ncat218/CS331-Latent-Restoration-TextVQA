# Model architecture audit

- Qwen2.5-VL-3B-Instruct loaded on H200 MIG 2g.35gb; 36 language decoder layers.
- PEFT 0.18.0 attaches rank 8, alpha 16, dropout 0.05 LoRA to 144 attention projections: q/k/v/o in each language layer.
- Trainable tensors: 288, representing 3,686,400 parameters (0.0981% of loaded model). All trainable parameter names are LoRA; none belong to vision.
- Vision encoder and base language weights are frozen. NB06 Enhancer frozen.
- BF16 language weights are supported on this GPU; vision stays FP32. This differs from prior FP16 inference, so historical FP16 predictions are not reused.
- The GPU probe performed answer-token forward/backward through both raw and enhanced paths. Both yielded finite CE and LoRA gradient; visual/Enhancer gradients were absent. Peak probe GPU memory was about 15 GB.
- Full module-name list and parameter inventory: `model_architecture_audit.json`.
