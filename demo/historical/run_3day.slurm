#!/bin/bash
#SBATCH --job-name=textvqa-demo-3d
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/textvqa_demo_h200/demo3d-%j.out
#SBATCH --error=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/textvqa_demo_h200/demo3d-%j.err
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export DEMO_PORT=7860
export DEMO_SMOKE_QID=34602
HERE=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/textvqa_demo_h200
if [ -s "$HERE/access_token.txt" ]; then
  export DEMO_ACCESS_TOKEN="$(cat "$HERE/access_token.txt")"
else
  export DEMO_ACCESS_TOKEN="$(/usr/bin/python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
fi
printf '%s\n' "$DEMO_ACCESS_TOKEN" > "$HERE/access_token.txt"
chmod 600 "$HERE/access_token.txt"
echo "DEMO_HOST=$(hostname) DEMO_PORT=$DEMO_PORT"
exec /datastore/dungmt/textvqa/Tuan/Q-LRG-Robust-Scene-Text-VQA/.venv/bin/python "$HERE/server.py"
