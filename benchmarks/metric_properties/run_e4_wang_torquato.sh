#!/bin/bash
#SBATCH --partition=keira
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4000
#SBATCH --time=02:00:00
#SBATCH --job-name=e4_wt
#SBATCH --output=e4_wt_%j.log
#SBATCH --error=e4_wt_%j.err
# ---------------------------------------------------------------------------
# E4b: Wang-Torquato isospectral pair.  CPU-only, single node, ~1 h worst case.
# Usage:
#   sbatch run_e4_wang_torquato.sh
# ---------------------------------------------------------------------------
set -euo pipefail

HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SRC="$HERE/../../../xtaldist-dev/src"

source /path/to/user_scratch/xtaldist_env/bin/activate

cd "$HERE"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

PYTHONPATH="$SRC" python3 -u e4_wang_torquato.py \
    --n-shell 400 \
    --k 100 \
    --k-lat 100 \
    --k-sweep 20 50 100 200 400 1000 2000 \
    --restarts 4 \
    --seed 0
