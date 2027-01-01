#!/usr/bin/env bash
#SBATCH --job-name=nb10-report-fix
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook10_h200/logs/%x-%j.out
#SBATCH --error=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook10_h200/logs/%x-%j.err
set -euo pipefail
PROJECT=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook10_h200
PY=/datastore/dungmt/textvqa/Danh/envs/plugnet_llm_reader_tf5/bin/python
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMP_NUM_THREADS=4
"$PY" "$PROJECT/postprocess10.py"
