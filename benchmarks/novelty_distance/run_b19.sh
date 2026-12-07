#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --job-name=b19
#SBATCH --output=logs/b19_%x_%j.out
#SBATCH --error=logs/b19_%x_%j.err
# P2 revised: duplicate detection tests. Usage: sbatch --job-name=.. [--time=..] run_b19.sh <b19_dedup_tests.py args>
# build: 6 x 10k generator sets + 9 variants of 5k (SpacegroupAnalyzer), minutes. featurize: ~110k structures per
# formulation at ~0.6 s/structure/core -> ~35 min on 32 cores (F9 ~1.5x). labels gen: same-formula pairs of
# 10k sets at ~0.024 s/pair. Ceilings unmeasured; 1.5 h.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd "$HERE"
echo "Start: $(date) $*"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u b19_dedup_tests.py "$@"
echo "End: $(date)"
