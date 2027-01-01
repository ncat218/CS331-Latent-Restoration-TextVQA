#!/bin/bash
#SBATCH --job-name=nb18b-audit
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4/slurm/audit-%j.out
#SBATCH --error=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4/slurm/audit-%j.err
set -euo pipefail
exec /datastore/dungmt/textvqa/Danh/envs/plugnet_llm_reader_tf5/bin/python /datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4/src/annotation_audit.py
