# Checkpoint audit

- NB06 reference: `/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook08_h200/runs/run_20261128_h200_v1/input/nb06/no_psu_best.pt`
- SHA256: `57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54`
- Step: 300; arm: `no_psu`; only `enhancer` module in checkpoint.
- Frozen for both primary LoRA arms. No PSU module, loss, optimizer, or gradient.
- Original NB06 visual hook in `src/qwen_wrap.py:EnhancedROIHook`; global image stays blurred and unmodified, ROI token features pass through Enhancer before Qwen language decoder.
- GPU gradient probe passed for Raw and Enhanced; vision and Enhancer gradients were absent.
