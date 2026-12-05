#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=pstr_validate
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/pstr_validate_%j.log
#SBATCH --error=logs/pstr_validate_%j.err
# D3: PettiforSTR retrieval validation against collaborator top-20 results.
# Loads ~1500 JARVIS structures, computes SiteStatsFingerprint + Pettifor
# composition embedding, checks top-20 overlap with collaborator.
# Outputs: results/metrics/pettiforstr_validation.csv
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY=/path/to/xtaldist_workspace/conda_envs/ML39/bin/python
mkdir -p "$HERE/logs"
cd "$HERE"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$PY" pettiforstr_eval.py --mode validate --sigma 5.0 --n-jobs 16
