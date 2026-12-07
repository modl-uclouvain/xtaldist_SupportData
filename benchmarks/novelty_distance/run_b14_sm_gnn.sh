#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b14_sm_gnn
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/b14_sm_gnn_%j.out
#SBATCH --error=logs/b14_sm_gnn_%j.err
# N14: StructureMatcher vs the 5 GNN-nearest training structures (35k raw test + generated).
# Identity step did 35k SM-on-top-5 in ~15 min on 32 workers; ceiling 45 min.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd "$HERE"
echo "Start: $(date)"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u b14_sm_gnn.py --n-jobs 32 "$@"
echo "End: $(date)"
