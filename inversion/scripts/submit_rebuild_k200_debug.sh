#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --cpus-per-task=16
#SBATCH --mem=30G
#SBATCH --time=00:20:00
#SBATCH --job-name=k200_rebuild_dbg
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/k200_rebuild_dbg_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/k200_rebuild_dbg_%j.err
# Debug for the k=200 cache rebuild with current xtaldist (I6.2 found AMD_chem mismatch).
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
T0=$(date +%s)
$PYTHON -u scripts/rebuild_cache.py --split test --n-samples 400 --n-workers 16 \
  --k 200 --k_lat 200 --chem_dim 40 --pca_dim 40 \
  --embedding mattervial_pca --embedding_composition mattervial --cache_suffix _v20261117
echo "ELAPSED_S $(( $(date +%s) - T0 )) for 400 structures on 16 workers"
$PYTHON - <<'PY'
import h5py, numpy as np
f = h5py.File("cache/test_n400_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5", "r")
r = f["r_vector"][:]; print("r_vector", r.shape, "cached", int(f["cached"][:].sum()), "nonzero rows", int((np.abs(r).sum(1) > 0).sum()))
PY
