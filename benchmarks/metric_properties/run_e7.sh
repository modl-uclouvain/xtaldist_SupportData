#!/bin/bash
#SBATCH --account=CHANGE_ME
#SBATCH --partition=debug
#SBATCH --job-name=e7_poly
#SBATCH --cpus-per-task=128
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=e7_%j.log
# ---------------------------------------------------------------------------
# E7 well-posed polymorph tasks:
#   T1 near-duplicate detection (R vs geometry-only AMD vs XRD)
#   T2 E_hull correlation (exploratory)
#   T3 retrieval against a 100K-structure database
# ~25 min on 128 cores (T3 database construction dominates).
# ---------------------------------------------------------------------------
set -euo pipefail

# sbatch copies the script to a spool dir, so $BASH_SOURCE/$0 are unreliable.
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SRC="$HERE/../../src"
PY="${PYTHON:-python}"

cd "$HERE"
PYTHONPATH="$SRC" OMP_NUM_THREADS=1 "$PY" e7_polymorph.py \
    --splits train val test \
    --tasks t1 t2 t3 \
    --k 100 --k-lat 100 \
    --t1-formulas 1500 \
    --t2-formulas 4000 \
    --t3-db 100000 --t3-queries 300 \
    --n-jobs "${SLURM_CPUS_PER_TASK:-128}"

# extended baselines on the same T1 pairs: SOAP, sine Coulomb matrix, random
# null, plus the supercell-invariance audit of every descriptor (~2 min)
PYTHONPATH="$SRC" OMP_NUM_THREADS=1 "$PY" e7_baselines.py \
    --splits train val test \
    --t1-formulas 1500 \
    --k 100 --k-lat 100 \
    --invariance 200 \
    --n-jobs "${SLURM_CPUS_PER_TASK:-128}"

PYTHONPATH="$SRC" "$PY" e7_make_plots.py
PYTHONPATH="$SRC" "$PY" build_deck.py
