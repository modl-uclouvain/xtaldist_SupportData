#!/bin/bash
#SBATCH --partition=keira
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=4000
#SBATCH --time=02:00:00
#SBATCH --job-name=e4_chir
#SBATCH --output=e4_chir_%j.log
#SBATCH --error=e4_chir_%j.err
# ---------------------------------------------------------------------------
# E4c: chirality degeneracy. Selects Sohncke-group structures from
# Alex-MP-20, builds each enantiomorph by inverting the fractional
# coordinates, and compares every block of R plus the PDD.
# Usage:
#   sbatch run_e4_chirality.sh
# ---------------------------------------------------------------------------
set -euo pipefail

HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SRC="$HERE/../../src"

source /path/to/user_scratch/xtaldist_env/bin/activate

cd "$HERE"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export ALEX_MP20_DIR="${ALEX_MP20_DIR:-/path/to/user_scratch/xtaldist_inv/data/alex_mp_20}"

PYTHONPATH="$SRC" python3 -u e4_chirality.py \
    --splits train val test \
    --k 100 \
    --k-lat 100 \
    --symprec 0.1 \
    --n-jobs "${SLURM_CPUS_PER_TASK:-32}"
