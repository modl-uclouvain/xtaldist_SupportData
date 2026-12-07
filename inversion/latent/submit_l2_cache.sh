#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=00:45:00
#SBATCH --job-name=l2_cache
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%j.err
# L2 pairs, interpolated R_ext cache and nominal ground truth (~250 lattice recoveries, ~2 min on 32 CPUs).
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/latent
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src
/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python -u l2_make_cache.py --n-jobs 32
