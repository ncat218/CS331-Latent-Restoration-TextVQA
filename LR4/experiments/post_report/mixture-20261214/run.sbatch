#!/usr/bin/env bash
set -euo pipefail
nvidia-smi
exec /datastore/dungmt/textvqa/Tuan/Q-LRG-Robust-Scene-Text-VQA/.venv/bin/python -B /datastore/dungmt/textvqa/Tuan/qlrg-latent-next/runs/mixture-20261214/source/launch.py --inside --run /datastore/dungmt/textvqa/Tuan/qlrg-latent-next/runs/mixture-20261214
