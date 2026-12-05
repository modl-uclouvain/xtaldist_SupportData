#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=rext_new
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=rext_new_gensets_%j.log
#SBATCH --error=rext_new_gensets_%j.err
# Rext featurization for xtalmet_mattergen and xtalmet_diffcsppp.
# rext_featurize.py skips existing cache files, so only new ones are built.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
cd "$HERE"
OMP_NUM_THREADS=1 "$PY" rext_featurize.py --n-jobs 16
