#!/bin/bash
#SBATCH --account=CHANGE_ME
#SBATCH --partition=debug
#SBATCH --job-name=e2_cont
#SBATCH --cpus-per-task=128
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=e2_%j.log
# ---------------------------------------------------------------------------
# E2 continuity / Lipschitz behaviour: full protocol.
#   Task A/B : 1,000 structures x 10 eps x 20 seeds = 200,000 perturbations
#   Task C   : 1,000 structures x 10 strains x 2 normalisations
# ~6 min on 128 cores.
# ---------------------------------------------------------------------------
set -euo pipefail

# sbatch copies the script to a spool dir, so $BASH_SOURCE/$0 are unreliable.
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SRC="$HERE/../../src"
PY="${PYTHON:-python}"       # e.g. PYTHON=$(which python)

cd "$HERE"
PYTHONPATH="$SRC" OMP_NUM_THREADS=1 "$PY" e2_continuity.py \
    --n-structures 1000 \
    --n-seeds 20 \
    --k 100 --k-lat 100 \
    --gaussian-subsample 200 \
    --dilation-structures 1000 \
    --shell-tol-sweep \
    --n-jobs "${SLURM_CPUS_PER_TASK:-128}"

PYTHONPATH="$SRC" "$PY" e2_make_plots.py
PYTHONPATH="$SRC" "$PY" build_deck.py
