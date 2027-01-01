#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export QLRG_FEATURE_CACHE_MODE=read-only
export QLRG_ENV=/datastore/dungmt/textvqa/Tuan/Q-LRG-Robust-Scene-Text-VQA/.venv
export QLRG_PATHS_CONFIG=/datastore/dungmt/textvqa/Tuan/Q-LRG-Robust-Scene-Text-VQA/configs/paths_hpc.yaml
bash scripts/check_environment.sh
exec /datastore/dungmt/textvqa/Tuan/Q-LRG-Robust-Scene-Text-VQA/.venv/bin/python -B -m scripts.final_evaluate /datastore/dungmt/textvqa/Tuan/Q-LRG-crop/runs/final-tooling-xszFH1L0/runs/final-official_val-5zxrc8y1
