#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=jarvis_rext_eval
#SBATCH --cpus-per-task=32
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=logs/jarvis_rext_eval_%j.log
#SBATCH --error=logs/jarvis_rext_eval_%j.err
# D3: JARVIS property-locality benchmark for R_ext (157-d).
# Outputs: results/metrics/summary_metrics_r_ext.csv
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
mkdir -p "$HERE/logs"
cd "$HERE"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$PY" jarvis_r_eval.py --mode r_ext --n-jobs 32
