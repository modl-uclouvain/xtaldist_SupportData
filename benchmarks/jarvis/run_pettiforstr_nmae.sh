#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=pstr_nmae
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=logs/pstr_nmae_%j.log
#SBATCH --error=logs/pstr_nmae_%j.err
# D3: PettiforSTR kNN nMAE on locked 10k JARVIS subset.
# Requires ML39 (matminer). Runs SiteStatsFingerprint + Pettifor kernel
# composition embedding for all 10k structures, then kNN regression.
# Outputs: results/metrics/summary_metrics_pettiforstr.csv
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY=/path/to/xtaldist_workspace/conda_envs/ML39/bin/python
mkdir -p "$HERE/logs"
cd "$HERE"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$PY" pettiforstr_eval.py --mode nmae --sigma 5.0 --n-jobs 32
