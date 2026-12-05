#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b2_nulls_v2
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=logs/b2_nulls_v2_%j.out
#SBATCH --error=logs/b2_nulls_v2_%j.err
# N2 null controls v2: CFTD with 20-seed random projection and bootstrap CI.
# Measured: featurise+score 84 sets ~2.9h on 16 CPUs; bootstrap (6 generators x 200, parallel) ~1h. +30% = 6h.
# Resumable: per-set JSON cache skips completed sets on restart.
# On timeout resubmit: sbatch --dependency=afterok:<jobid> run_b2_nulls_v2.sh
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$HERE"
echo "Start: $(date)"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python b2_nulls_v2.py --n-jobs 16 --n-seeds 20 --n-bootstrap 200
echo "End: $(date)"
