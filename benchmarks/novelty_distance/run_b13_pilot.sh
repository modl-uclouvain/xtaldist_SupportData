#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b13_pilot
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/b13_pilot_%j.out
#SBATCH --error=logs/b13_pilot_%j.err
# Novelty reframe pilot (reports/NOVELTY_REFRAME_PLAN.md step 1): 50 structures per set.
# Debug run (n=3, 400-structure reference) on the login node: 2.5 min. Estimated ceiling for
# n=50 with the full 27k reference ~45 min (train featurisation, 70 relaxations), +30% -> 1h.
# Resumable: per-set results cached in data/n13_pilot_cache/main/.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd "$HERE"
echo "Start: $(date)"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python b13_pilot.py --n 50 --n-relax 10 --n-jobs 16
echo "End: $(date)"
