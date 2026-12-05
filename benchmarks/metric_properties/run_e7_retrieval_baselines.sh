#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --job-name=e7_ret
#SBATCH --cpus-per-task=128
#SBATCH --mem=240G
#SBATCH --time=02:00:00
#SBATCH --output=e7_ret_%j.log
# E7 T3' : perturbed-query retrieval under R + geometric AMD + XRD + Coulomb.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SRC="$HERE/../../src"
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
PQ=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/data/alex_mp_20
cd "$HERE"
PYTHONPATH="$SRC" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" \
    e7_retrieval_baselines.py \
    --parquet-dir "$PQ" --splits train val test \
    --k 100 --k-lat 100 \
    --t3-db 100000 --t3-queries 300 \
    --n-jobs "${SLURM_CPUS_PER_TASK:-128}"
echo "e7 retrieval baselines done"
