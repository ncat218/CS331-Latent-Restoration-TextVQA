#!/usr/bin/env bash
#SBATCH --job-name=nb12-params
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200/logs/%x-%j.out
#SBATCH --error=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200/logs/%x-%j.err
set -euo pipefail
PROJECT=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook12_h200
PY=/datastore/dungmt/textvqa/Danh/envs/plugnet_llm_reader_tf5/bin/python
"$PY" "$PROJECT/parameter_counts12.py"
