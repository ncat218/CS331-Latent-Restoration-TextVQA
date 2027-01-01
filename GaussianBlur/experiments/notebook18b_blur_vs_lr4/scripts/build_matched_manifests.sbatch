#!/bin/bash
#SBATCH --job-name=nb18b-audit
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4/logs/audit-%j.out
#SBATCH --error=/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4/logs/audit-%j.err
set -euo pipefail
python /datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook18b_blur_vs_lr4/scripts/build_matched_manifests.py
