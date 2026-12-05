#!/bin/bash
#SBATCH --account=CHANGE_ME
#SBATCH --partition=batch
#SBATCH --job-name=e1_10k
#SBATCH --cpus-per-task=128
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=e1_10k_%j.log
# ---------------------------------------------------------------------------
# E1 supercell-safety on the full 10,000-structure sample (manuscript number).
# ~2 min of compute on 128 cores; wide time limit is just a safety margin.
# Short enough for the debug partition too:  change -p to debug, time 00:20:00.
# ---------------------------------------------------------------------------
set -euo pipefail

# absolute path (sbatch copies the script to a spool dir, so $BASH_SOURCE and
# $0 are unreliable; $SLURM_SUBMIT_DIR is the dir you ran sbatch from).
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SRC="$HERE/../../src"
PY="${PYTHON:-python}"       # e.g. PYTHON=$(which python) before sbatch

cd "$HERE"
PYTHONPATH="$SRC" OMP_NUM_THREADS=1 "$PY" e1_supercell_safety.py \
    --n-structures 10000 \
    --n-jobs "${SLURM_CPUS_PER_TASK:-128}" \
    --tag _n10000

# regenerate the figures from the 10k JSON
PYTHONPATH="$SRC" "$PY" e1_make_plots.py \
    --json figures/e1_supercell_safety_n10000.json
