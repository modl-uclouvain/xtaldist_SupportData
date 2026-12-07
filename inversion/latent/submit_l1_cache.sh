#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=00:45:00
#SBATCH --job-name=l1_cache
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%j.err
# L1 noisy caches (4 sigma x 220 rows; ~7 s per lattice recovery -> ~3 min on 32 CPUs + 4 x 1 GB copies).
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/latent
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src
/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python -u l1_make_noisy_cache.py --n-jobs 32
