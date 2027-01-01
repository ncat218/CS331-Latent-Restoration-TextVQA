#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export QLRG_PATHS_CONFIG=/datastore/dungmt/textvqa/Tuan/Q-LRG-crop/configs/paths_hpc.yaml
export PYTHONPATH=/datastore/dungmt/textvqa/Tuan/qlrg-checkpoint-matrix-3ca5992
nvidia-smi
exec /datastore/dungmt/textvqa/Tuan/Q-LRG-Robust-Scene-Text-VQA/.venv/bin/python -B -m scripts.checkpoint_matrix /datastore/dungmt/textvqa/Tuan/qlrg-checkpoint-matrix-3ca5992/runs/checkpoint-matrix-bzv8yp02
