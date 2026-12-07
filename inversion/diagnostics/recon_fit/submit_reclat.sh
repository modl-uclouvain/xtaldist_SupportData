#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --job-name=diag_fit_reclat
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/recon_fit/fit_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/recon_fit/fit_%j.err
# I-n: 100 rows (N=11, 12) x 5 optimiser settings; measured 17-50 s per fit (test jobs 17127175, 17127182)
# -> ~5 CPU-h, ~15 min on 32 workers; each task reloads the test parquet (memory), ceiling 2 h.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/recon_fit
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src
/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python -u diag_fit.py --n-jobs 32 --settings reclat reclat_wide --out diag_fit_reclat.json
