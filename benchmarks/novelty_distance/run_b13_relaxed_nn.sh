#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b13_relaxed_nn
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/b13_relaxed_nn_%j.out
#SBATCH --error=logs/b13_relaxed_nn_%j.err
# N13: nearest training structure of the 3.5k relaxed structures (featurise + top-5 + StructureMatcher).
# Identity step ran ~8 s / 100 structures on 8 workers; 3.5k on 32 workers plus loading ~10 min, ceiling 30 min.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd "$HERE"
echo "Start: $(date)"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u b13_relaxed_nn.py --n-jobs 32 "$@"
echo "End: $(date)"
