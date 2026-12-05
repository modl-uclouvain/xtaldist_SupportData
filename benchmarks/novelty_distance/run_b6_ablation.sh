#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b6_ablation
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=02:00:00
#SBATCH --output=logs/b6_ablation_%j.out
#SBATCH --error=logs/b6_ablation_%j.err
# Full run: 300 queries, all 6 R variants, lc scale.
# Realistic ceiling ~1.5h (300q, 6 variants, cached DB); +30% = 2h.
# Resumable via n_queries-tagged query caches; resubmit on timeout.
# Submit after debug run completes without errors.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$HERE"
echo "Start: $(date)"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python b6_retrieval.py \
    --n-queries 300 \
    --n-jobs 32 \
    --scale lc \
    --variant full,no_lat,no_gauss,no_scale,r_crys,amd_only
echo "End: $(date)"
