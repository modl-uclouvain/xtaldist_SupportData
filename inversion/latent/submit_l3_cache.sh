#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --job-name=l3_cache
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%j.err
# L3 sampler and cache (latent/l3_make_cache.py). Test: --s-per-n 2 on debug. Ceiling from the test.
set -euo pipefail
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
python -u latent/l3_make_cache.py --n-jobs 32 "$@"
