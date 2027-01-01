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
