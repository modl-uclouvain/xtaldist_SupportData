#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b14_score
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/b14_score_%j.out
#SBATCH --error=logs/b14_score_%j.err
# N14 component D: TNovD / CFTD (GNN identity, as published) with per-structure contributions.
# Usage: sbatch [--time=...] run_b14_score.sh [--sets ...] --out <name>.json
# Exact OT on 5k x 20k: time per set measured by the validation run (xtalmet_adit).
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd "$HERE"
echo "Start: $(date)"
OMP_NUM_THREADS=8 python -u b14_score.py "$@"
echo "End: $(date)"
