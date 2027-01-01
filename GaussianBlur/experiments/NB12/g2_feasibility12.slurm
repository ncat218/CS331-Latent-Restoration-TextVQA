#!/usr/bin/env bash
#SBATCH --job-name=nb12-g2-audit
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200/logs/%x-%j.out
#SBATCH --error=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200/logs/%x-%j.err
set -euo pipefail
PROJECT=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200
PY=/datastore/dungmt/textvqa/Danh/envs/plugnet_llm_reader_tf5/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
"$PY" "$PROJECT/g2_feasibility12.py"
