#!/bin/bash
#SBATCH --job-name=nb16-arch
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_enhancer_lora_ablation/logs/arch-%j.out
#SBATCH --error=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_enhancer_lora_ablation/logs/arch-%j.err
set -euo pipefail
P=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_enhancer_lora_ablation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$P/vendor:$P/source"
exec /datastore/dungmt/textvqa/Danh/envs/plugnet_llm_reader_tf5/bin/python "$P/architecture_preflight16.py"
