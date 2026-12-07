#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b13_analyze
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/b13_analyze_%j.out
#SBATCH --error=logs/b13_analyze_%j.err
# N13 CPU analysis: energy above hull for ~35k single points (serial phase-diagram queries) and
# R / StructureMatcher before vs after relaxation for 3.5k relaxed structures. Not timed at full
# size; the hull queries dominate, 1.5 h is a conservative first ceiling.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd "$HERE"
echo "Start: $(date)"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u b13_analyze.py --n-jobs 32 "$@"
echo "End: $(date)"
