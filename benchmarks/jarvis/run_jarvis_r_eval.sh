#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=jarvis_r_eval
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=logs/jarvis_r_eval_%j.log
#SBATCH --error=logs/jarvis_r_eval_%j.err
# D3: JARVIS property-locality benchmark for R (r_full mode).
# Sweeps λ ∈ {0, 0.25, 0.5, 0.75, 1} with lc scale and hull embeddings.
# Outputs: results/metrics/summary_metrics_r_full.csv
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
mkdir -p "$HERE/logs"
cd "$HERE"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$PY" jarvis_r_eval.py --mode r_full --n-jobs 32
