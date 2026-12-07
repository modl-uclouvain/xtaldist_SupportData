#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=large
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --time=01:00:00
#SBATCH --job-name=mid_proj
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.err
# Strategy e (projection) on all 150 rows; ~250 starts at 3-60 s each on 64 workers (test: 76 s for 5 starts).
# Ceiling ~20 min + 30 %, rounded to 1 h. Resumable (proj.jsonl).
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint
python -u m3_project.py --rows all --out m3/proj --n-jobs 32 2>&1 | grep -v "Warn\|target_vol" | tail -200
