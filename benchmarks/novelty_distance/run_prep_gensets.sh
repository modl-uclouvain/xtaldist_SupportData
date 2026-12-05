#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=prep_gensets
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=prep_gensets_%j.log
#SBATCH --error=prep_gensets_%j.err
# Prepare gen-set subsamples for mattergen and diffcsppp (already downloaded
# to data/xtalmet_models/; gen_sets/mp20 only has 4 models so far).
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
cd "$HERE"
OMP_NUM_THREADS=1 "$PY" prep_gen_sets.py --dataset mp20
