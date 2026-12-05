#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b1_nulls_v2_time
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=02:00:00
#SBATCH --output=logs/b1_nulls_v2_timing_%j.out
#SBATCH --error=logs/b1_nulls_v2_timing_%j.err
# Timing test: 1 set, 3 seeds, 10 bootstrap samples.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$HERE"
echo "Start: $(date)"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python b1_nulls_v2.py --n-jobs 4 --n-seeds 3 --n-bootstrap 10 \
    --limit-sets 1 --out-tag _timing
echo "End: $(date)"
