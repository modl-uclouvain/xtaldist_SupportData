#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b1_nulls_v2
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/b1_nulls_v2_%j.out
#SBATCH --error=logs/b1_nulls_v2_%j.err
# N1 null controls v2: TNovD with 20-seed random projection and bootstrap CI.
# Scoring (84 sets) is cached from job 17041986; this run does the bootstrap: 48 blocks of 25
# half-samples (~75 min each) on 32 workers -> ceiling ~3h, +30% -> 4h. Blocks are resumable.
# Resumable: per-set JSON cache skips completed sets on restart.
# On timeout resubmit: sbatch --dependency=afterok:<jobid> run_b1_nulls_v2.sh
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$HERE"
echo "Start: $(date)"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python b1_nulls_v2.py --n-jobs 32 --n-seeds 20 --n-bootstrap 200
echo "End: $(date)"
