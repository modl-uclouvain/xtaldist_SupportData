#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b6_ablation_dbg
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=00:15:00
#SBATCH --output=logs/b6_ablation_debug_%j.out
#SBATCH --error=logs/b6_ablation_debug_%j.err
# Debug: 30 queries, all 6 R variants, lc scale.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$HERE"
echo "Start: $(date)"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python b6_retrieval.py \
    --n-queries 30 \
    --n-jobs 8 \
    --scale lc \
    --variant full,no_lat,no_gauss,no_scale,r_crys,amd_only
echo "End: $(date)"
