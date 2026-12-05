#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b11_uncertainty
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=b11_uncertainty_%j.log
#SBATCH --error=b11_uncertainty_%j.err
# D6 — bootstrap CIs for TNovD eucl_gold scores.
# B=200 bootstrap × 5 calib seeds × 4 gen sets × 16 parallel workers.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
cd "$HERE"
OMP_NUM_THREADS=1 "$PY" b11_tnovd_uncertainty.py --n-bootstrap 200 --n-calib 5 --n-jobs 16
