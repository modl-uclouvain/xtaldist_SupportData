#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b13_identity
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:35:00
#SBATCH --output=logs/b13_identity_%j.out
#SBATCH --error=logs/b13_identity_%j.err
# N13 CPU step (components A, B): ~40k query structures (5 x 1000 controls, 5k test, 6 x 5k generated).
# Measured (--limit 100 test, 8 workers): ~8 s per 100 structures -> ~13 min on 32 workers plus
# ~10 min of set construction; ceiling ~25 min, +30% -> 35 min. Resumable per 500-structure chunk.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd "$HERE"
echo "Start: $(date)"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u b13_identity.py --n-jobs 32 "$@"
echo "End: $(date)"
