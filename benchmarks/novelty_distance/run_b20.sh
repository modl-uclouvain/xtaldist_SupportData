#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b20
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/b20_%x_%j.out
#SBATCH --error=logs/b20_%x_%j.err
# P5: relaxed-structure featurisation (35k per formulation, ~25 min on 32 cores; F9 ~40 min) and analysis.
# Featurisation: F0 train (27k) took 17 min on 16 cores (b13 pilot); 10 sets (~66k) on 32 cores ~25 min
# per formulation, ceiling 1.5 h (R_ext not timed). Analysis: minutes.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd "$HERE"
echo "Start: $(date) $*"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u b20_relax_forms.py "$@"
echo "End: $(date)"
