#!/usr/bin/env bash
#SBATCH --job-name=nb11-kd-resume
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook11_h200/logs/%x-%j.out
#SBATCH --error=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook11_h200/logs/%x-%j.err
set -euo pipefail
PROJECT=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/plugnet_notebook11_h200
PY=/datastore/dungmt/textvqa/Danh/envs/plugnet_llm_reader_tf5/bin/python
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MPLBACKEND=Agg
export HF_HOME=/datastore/dungmt/textvqa/data/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=$PROJECT/work/tmp
mkdir -p "$TMPDIR" "$PROJECT/logs"
case "$(readlink -f "$PROJECT")" in /datastore/dungmt/textvqa/Danh/*) ;; *) exit 2;; esac
date -Is
hostname
nvidia-smi -L
"$PY" "$PROJECT/checkpoint_gc11.py" --watch &
GC_PID=$!
trap 'kill "$GC_PID" 2>/dev/null || true' EXIT
"$PY" "$PROJECT/train11.py"
kill "$GC_PID" 2>/dev/null || true
wait "$GC_PID" 2>/dev/null || true
"$PY" "$PROJECT/checkpoint_gc11.py"
"$PY" "$PROJECT/eval11.py"
"$PY" "$PROJECT/postprocess11.py"
date -Is
