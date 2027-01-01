#!/usr/bin/env bash
#SBATCH --job-name=nb13b-vqa
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --chdir=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook13b_h200
#SBATCH --output=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook13b_h200/logs/%x-%j.out
#SBATCH --error=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook13b_h200/logs/%x-%j.err
set -euo pipefail
P=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook13b_h200
PY=/datastore/dungmt/textvqa/Danh/envs/plugnet_llm_reader_tf5/bin/python
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MPLBACKEND=Agg
export HF_HOME=$P/work/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR=$P/work
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case "$(readlink -f "$P")" in /datastore/dungmt/textvqa/Danh/*) ;; *) exit 2;; esac
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
"$PY" "$P/common13b.py"
"$PY" "$P/train13b.py"
"$PY" "$P/eval13b.py"
"$PY" "$P/postprocess13b.py"
