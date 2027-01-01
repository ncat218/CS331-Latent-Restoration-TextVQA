# Notebook 15 feasibility and runtime

CPU preflight: 1,000 questions and image IDs; 980 real Qwen-grounded ROIs and 20 full-image fallbacks; 20% expansion matches locked geometry; NB06 checkpoint SHA256 and step verified. CPU processor test on five representative QA verified exact 576 and 288 merged-token counts for both global and ROI. Full GPU check is in-job.

All 18 arms require 18,000 Qwen generation calls, compared with Notebook 14's 5,000 calls in 1 h 25 min. Estimate roughly 5?7 hours plus postprocessing, within a 16-hour H200 MIG job. One model load and one Enhancer load. Images and crops are rendered once per question and reused across arms in memory. JSONL output is resumable per arm and question ID. Trainable parameter count = 0.

The historical cohort is already viewed. No verified answer-region labels exist. Question-type groups are keyword heuristics and cannot support categorical causal claims. Fixed token canvas introduces neutral padding; its effect cannot be separated from token budget without another control.
