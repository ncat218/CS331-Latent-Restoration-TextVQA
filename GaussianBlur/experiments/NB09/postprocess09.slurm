#!/usr/bin/env bash
#SBATCH --job-name=nb09-report
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook09_h200/logs/%x-%j.out
#SBATCH --error=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook09_h200/logs/%x-%j.err
set -euo pipefail
PROJECT=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook09_h200
PY=/datastore/dungmt/textvqa/Danh/envs/plugnet_llm_reader_tf5/bin/python
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMP_NUM_THREADS=4
case "$(readlink -f "$PROJECT")" in /datastore/dungmt/textvqa/Danh/*) ;; *) exit 2;; esac
"$PY" "$PROJECT/postprocess09.py"
