#!/bin/bash
#SBATCH --job-name=nb16-clean-report
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_enhancer_lora_ablation/logs/clean-report-%j.out
#SBATCH --error=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_enhancer_lora_ablation/logs/clean-report-%j.err
set -euo pipefail
P=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_enhancer_lora_ablation
export PYTHONPATH="$P/vendor:$P/source:$P"
export MPLBACKEND=Agg
exec /datastore/dungmt/textvqa/Danh/envs/plugnet_llm_reader_tf5/bin/python "$P/clean_postprocess16.py"
