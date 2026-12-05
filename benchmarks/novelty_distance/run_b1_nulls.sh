#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b1_nulls
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=logs/b1_nulls_%j.out
#SBATCH --error=logs/b1_nulls_%j.err
# N1 null controls: TNovD with random / composition-only / plain-AMD featurisers.
# Resumable (per-set JSON in data/n1_null_scores/).  Extra args are passed
# through, e.g. for the debug smoke test:
#   sbatch --partition=debug --time=01:30:00 run_b1_nulls.sh --limit-sets 3 --out-tag _test
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$HERE"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python b1_nulls.py --n-jobs 12 "$@"
