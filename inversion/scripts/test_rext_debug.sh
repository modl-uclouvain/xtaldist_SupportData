#!/bin/bash
#SBATCH --job-name=rext_debug
#SBATCH --partition=debug
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/test_rext_debug_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/test_rext_debug_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# orb_env: torch + wyckoff + xtaldist (via PYTHONPATH)
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh
conda activate orb_env
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src${PYTHONPATH:+:$PYTHONPATH}

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv

echo "=== Import check ==="
python -c "
import sys
sys.path.insert(0, 'common')
from alexandria_dataset import AlexandriaDataset
import wyckoff, xtaldist, torch
print(f'torch {torch.__version__}, wyckoff ok, xtaldist ok')
"

echo "=== Small cache build: 300 structs, 4 workers ==="
# AlexandriaDataset has per-entry resume — safe to kill and restart
python scripts/rebuild_cache.py \
  --k 50 \
  --k_lat 50 \
  --chem_dim 40 \
  --pca_dim 40 \
  --embedding mattervial_pca \
  --embedding_composition mattervial_nmf \
  --n-samples 300 \
  --n-workers 4

echo "=== Run 2: should report all splits already cached ==="
python scripts/rebuild_cache.py \
  --k 50 \
  --k_lat 50 \
  --chem_dim 40 \
  --pca_dim 40 \
  --embedding mattervial_pca \
  --embedding_composition mattervial_nmf \
  --n-samples 300 \
  --n-workers 4

echo "DONE"
