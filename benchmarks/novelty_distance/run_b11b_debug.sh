#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --job-name=b11b_debug
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --output=logs/b11b_debug_%j.log
#SBATCH --error=logs/b11b_debug_%j.err
# Debug test for b11b: (1) small --limit run of the full pipeline,
# (2) full-size timing + reproduction check (clean_test, b=0, c=0 only;
#     expect tau=0.4519, M=3.377, clean_test total=2.433 from n1 JSON).
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" b11b_tnovd_uncertainty_ref.py --limit 600 --n-bootstrap 3 --n-calib 2 --n-jobs 4 --tag _debug
"$PY" b11b_tnovd_uncertainty_ref.py --n-bootstrap 0 --n-calib 0 --n-jobs 1 --sets clean_test xtalmet_adit --tag _timing
