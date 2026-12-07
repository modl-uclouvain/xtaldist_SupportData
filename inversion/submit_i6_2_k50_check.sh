#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --job-name=i6_2_k50
#SBATCH --output=i6_2_k50_%j.out
#SBATCH --error=i6_2_k50_%j.err
# I6.2 for the k=50 R_ext caches (NMF-30): 200 random rows each of test and train vs current xtaldist.
# k=200 version took 1.2 min for 200 rows; k=50 is cheaper. Ceiling ~10 min (train parquet load), +30% -> 15, rounded 20.
set -euo pipefail
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
for s in test train; do
  $PYTHON -u scripts/check_cache_consistency.py --split $s --k 50 --emb-comp mattervial_nmf --n-workers 8 \
    --cache common/cache/${s}_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5 \
    --out manneback_check/i6_2_cache_consistency_k50_${s}.json
done
