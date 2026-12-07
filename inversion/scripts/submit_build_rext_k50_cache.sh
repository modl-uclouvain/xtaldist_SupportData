#!/bin/bash
#SBATCH --job-name=rext_k50
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/cache_rext_k50_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/cache_rext_k50_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# orb_env: has torch + wyckoff + xtaldist (via PYTHONPATH)
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh
conda activate orb_env
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src${PYTHONPATH:+:$PYTHONPATH}

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv

# R_ext at k=50, k_lat=50, NMF-30 composition
# AlexandriaDataset has per-entry checkpointing — safe to kill and resume
python scripts/rebuild_cache.py \
  --k 50 \
  --k_lat 50 \
  --chem_dim 40 \
  --pca_dim 40 \
  --embedding mattervial_pca \
  --embedding_composition mattervial_nmf

echo "Done."
