#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=i6_2_cache
#SBATCH --output=i6_2_cache_%j.out
#SBATCH --error=i6_2_cache_%j.err
# I6.2: recompute R_ext (k=200) for 200 random test rows; compare to cached r_vector.
# Ceiling ~20 min (200 structures, k=200, 8 workers); +30% -> 30 min.
set -euo pipefail
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
$PYTHON -u scripts/check_cache_consistency.py --n-workers 8
