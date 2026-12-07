#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b14_copy_fair
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/b14_copy_fair_%j.out
#SBATCH --error=logs/b14_copy_fair_%j.err
# N14: copy detection against R- and GNN-found StructureMatcher labels (light: 35k Chebyshev searches
# within same-formula groups, JSON loading); ceiling 30 min.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd "$HERE"
echo "Start: $(date)"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u b14_copy_fair.py "$@"
echo "End: $(date)"
