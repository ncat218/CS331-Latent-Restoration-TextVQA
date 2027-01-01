#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export QLRG_ENV="$3"
bash scripts/check_environment.sh
exec "$QLRG_ENV/bin/python" -B "$1/pre_11305.py" "$1" "$2"
