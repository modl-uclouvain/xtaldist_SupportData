#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --job-name=mid_prep
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.err
# M2 image cache (m2_build.py build + validate) and M3 caches a/b (m3_build.py caches). Minutes.
set -euo pipefail
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint
python -u m2_build.py build --n-jobs 16
python -u m2_build.py validate --n-jobs 16 --n-val 20
python -u m3_build.py caches
