#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --job-name=mid_testproj
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.err
# Projection (strategy e) test after adding the memory limit and the flat-cell rejection (rows 1, 10, 61).
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint
/usr/bin/time -v python -u m3_project.py --rows 1,10,61 --out test/m3/proj --n-jobs 5 2>&1 | grep -v "Warn\|target_vol" | tail -25
