#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=jarvis_pdd
#SBATCH --cpus-per-task=32
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=logs/jarvis_pdd_%j.log
#SBATCH --error=logs/jarvis_pdd_%j.err
# D3: JARVIS PDD-EMD baseline (k=50, collapse=True, ~2 core-hours).
# Outputs: results/metrics/summary_metrics_pdd_emd.csv
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
mkdir -p "$HERE/logs"
cd "$HERE"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$PY" jarvis_r_eval.py --mode pdd_emd --n-jobs 32 --pdd-k 50
