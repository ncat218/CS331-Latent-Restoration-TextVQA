# Local Replay · Final Rev

Open [replay/index.html](replay/index.html) from a local copy. Select Blur or LR4 and press **Phát lại so sánh**. The seven shortcuts reproduce the case selection in the report. Filter by score change or search by question ID, text or image ID.

Q34803 and Q13228 show the original report screenshots cropped in the browser to the input panels. For other questions, choose the matching TextVQA image locally to see the original and, when available, its saved Blur ROI. File names are checked by image ID. No images are uploaded. Predictions and scores are available offline for every row.

[Replay data](replay/data.js) pairs saved predictions with the most frequent normalized reference answer. Scores come directly from the original runs. The overview averages unrounded soft scores separately within each cohort.

- Blur · 1,000 NB14 questions, [transitions](../GaussianBlur/experiments/NB14/results/per_question_transitions.csv) joined to the [manifest](fixtures/evaluation_manifest.json) by question and image ID.
- LR4 · 3,473 val_inner questions from the [11305 run](../LR4/experiments/s1_11305/run.json), `s1/review.html` arms A0 and S1b. The 5,000-question official validation set is separate.

Replay does not measure latency or run Qwen. The following server is for live inference and also requires the unpublished S1b-blur weights.

# Shared HTTP demo

Python ThreadingHTTPServer with HTML/JavaScript. Historical source is preserved in historical/.
server.py changes asset paths and configurable bind address only, preserving model algorithms.

Use Python 3.10 and the reader environment. Copy configs/paths.example.json to configs/paths.local.json.
Fill textvqa, hf_hub and the A_S1b, A_S1b_blur, B_NB06 checkpoint paths.

    python demo/start.py --check
    # Set DEMO_ACCESS_TOKEN in your own shell, without saving it to Git.
    python demo/start.py --host 127.0.0.1 --port 7860

Open http://127.0.0.1:7860/?token=YOUR_LOCAL_TOKEN.
The check command verifies checkpoint hashes without GPU inference.

Supports manifest cases, uploaded images, questions, ROI preview and live Qwen grounding.
The reader uses Workflow A BF16 prompt/processor with Workflow B ROI resize.
This is a qualitative shared demo, not an exact NB14 benchmark. CLEAN means input image.

Original log records a successful smoke case. Export validation does not rerun GPU inference.
Live GUI screenshots have not been supplied. Dependencies and dataset assets are external.
The original server may no longer be online.
