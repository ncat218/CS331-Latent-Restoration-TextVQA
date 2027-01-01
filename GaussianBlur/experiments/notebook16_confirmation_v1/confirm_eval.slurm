#!/usr/bin/env bash
#SBATCH --job-name=nb16-confirm
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --chdir=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_confirmation_v1
#SBATCH --output=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_confirmation_v1/logs/confirm-%x-%j.out
#SBATCH --error=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_confirmation_v1/logs/confirm-%x-%j.err
set -euo pipefail
P=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_confirmation_v1
PY=/datastore/dungmt/textvqa/Danh/envs/plugnet_llm_reader_tf5/bin/python
: "${GROUP:?GROUP must be frozen, raw or enhanced}"
test -s "$P/roi_manifest.json"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export HF_HOME=$P/work/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR=$P/work
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PY" "$P/confirm_eval.py" --group "$GROUP"
