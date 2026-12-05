#!/bin/bash
#SBATCH --account=CHANGE_ME
#SBATCH --partition=debug
#SBATCH --job-name=e8_hier
#SBATCH --cpus-per-task=128
#SBATCH --mem=180G
#SBATCH --time=01:00:00
#SBATCH --output=e8_%j.log
# ---------------------------------------------------------------------------
# E8 chemical-hierarchy statistics:
#   Part 1  six-perovskite worked example (both fusion modes)
#   Part 2  ~100 prototype families x 3 triplet types, lambda sweep,
#           bootstrap 95% CIs over families
# ~90 s on 128 cores, plus a far-substitution sensitivity run.
# ---------------------------------------------------------------------------
set -euo pipefail

# sbatch copies the script to a spool dir, so $BASH_SOURCE/$0 are unreliable.
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SRC="$HERE/../../src"
PY="${PYTHON:-python}"       # e.g. PYTHON=$(which python)
NJ="${SLURM_CPUS_PER_TASK:-128}"

cd "$HERE"

# main run (far substitution = most distant element in the pool)
PYTHONPATH="$SRC" OMP_NUM_THREADS=1 "$PY" e8_hierarchy.py \
    --splits train --n-families 100 --n-reps 3 --k 50 \
    --n-boot 4000 --n-jobs "$NJ"

# sensitivity: moderately-far substitution instead of maximally-far
PYTHONPATH="$SRC" OMP_NUM_THREADS=1 "$PY" e8_hierarchy.py \
    --splits train --n-families 100 --n-reps 3 --k 50 \
    --n-boot 2000 --n-jobs "$NJ" \
    --far-percentile 75 --skip-worked-example --tag _p75

PYTHONPATH="$SRC" "$PY" e8_make_plots.py
PYTHONPATH="$SRC" "$PY" build_deck.py
