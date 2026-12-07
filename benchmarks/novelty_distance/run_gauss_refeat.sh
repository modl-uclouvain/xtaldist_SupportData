#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=gauss_refeat
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=gauss_refeat_%j.log
#SBATCH --error=gauss_refeat_%j.err
# Recompute all gauss_cache sidecars after the 1-D site-embedding
# normalisation fix (io.py: d=1 embeddings now kept raw).
set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python gauss_featurize.py --force --n-jobs 60
