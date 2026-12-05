#!/bin/bash
#SBATCH --account=CHANGE_ME
#SBATCH --partition=debug
#SBATCH --job-name=e4_deg
#SBATCH --cpus-per-task=128
#SBATCH --mem=180G
#SBATCH --time=01:00:00
#SBATCH --output=e4_%j.log
# ---------------------------------------------------------------------------
# E4 species-swap degeneracy: all equimolar binaries of Alex-MP-20 (8,516),
# each paired with its exact A<->B antistructure. ~2.5 min on 128 cores.
# ---------------------------------------------------------------------------
set -euo pipefail

# sbatch copies the script to a spool dir, so $BASH_SOURCE/$0 are unreliable.
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SRC="$HERE/../../src"
PY="${PYTHON:-python}"       # e.g. PYTHON=$(which python)

cd "$HERE"
PYTHONPATH="$SRC" OMP_NUM_THREADS=1 "$PY" e4_degeneracy.py \
    --splits train val test \
    --k 100 --k-lat 100 \
    --n-jobs "${SLURM_CPUS_PER_TASK:-128}"

PYTHONPATH="$SRC" "$PY" e4_make_plots.py
PYTHONPATH="$SRC" "$PY" build_deck.py
