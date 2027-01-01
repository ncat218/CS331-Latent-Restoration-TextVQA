#!/bin/bash
#SBATCH --job-name=nb18b-train
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4/slurm/train-%j.out
#SBATCH --error=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4/slurm/train-%j.err
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6
test -n "${NB18B_ARM:?}"
exec /datastore/dungmt/textvqa/Danh/envs/plugnet_llm_reader_tf5/bin/python /datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4/src/train_pair.py
