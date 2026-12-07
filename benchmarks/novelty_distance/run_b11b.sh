#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b11b_ci
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=logs/b11b_ci_%j.log
#SBATCH --error=logs/b11b_ci_%j.err
# Bootstrap CIs for TNovD R_eucl Goldilocks on the n1 protocol (train ref).
# ~1430 exact OT solves at ~27 s each (debug job 16879682); resumable via
# data/n11b_ckpt/.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" b11b_tnovd_uncertainty_ref.py --n-bootstrap 200 --n-calib 20 --n-jobs 16
