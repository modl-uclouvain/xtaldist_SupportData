#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=k200_rebuild
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/k200_rebuild_%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/k200_rebuild_%x_%j.err
# Rebuild one split of the k=200 R_ext cache with current xtaldist (I6.2 AMD_chem mismatch).
# Usage: sbatch --job-name=k200_<split> --cpus-per-task=N --mem=XG --time=HH:MM:SS submit_rebuild_k200.sh <split>
# Rate from debug: ~0.78 structures/s per worker.
#   train (540k): batch partition, 128 CPUs, --mem=0: ceiling ~1.5h, +30% -> 2h.
#   val/test (67k): shared, 32 CPUs: ~45 min -> 1h.
# Resumable: the cache has per-entry 'cached' flags; on timeout resubmit the same command.
set -euo pipefail
SPLIT=$1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
$PYTHON -u scripts/rebuild_cache.py --split $SPLIT --n-workers $SLURM_CPUS_PER_TASK \
  --k 200 --k_lat 200 --chem_dim 40 --pca_dim 40 \
  --embedding mattervial_pca --embedding_composition mattervial --cache_suffix _v20261117
