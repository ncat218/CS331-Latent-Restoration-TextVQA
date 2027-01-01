#!/bin/bash
#SBATCH --job-name=roi-cost-blur
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/textvqa_demo_h200/roi-cost-%j.out
#SBATCH --error=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/textvqa_demo_h200/roi-cost-%j.err

set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
HERE=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/textvqa_demo_h200
OUT="$HERE/cost_runs/job_${SLURM_JOB_ID}"
mkdir -p "$HERE/cost_runs"
exec /datastore/dungmt/textvqa/Tuan/Q-LRG-Robust-Scene-Text-VQA/.venv/bin/python \
  "$HERE/cost_benchmark.py" --out "$OUT"
