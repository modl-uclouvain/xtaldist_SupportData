#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --job-name=d2a_chem
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/recon_fit/d2a_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/recon_fit/d2a_%j.err
# D2a: element-assignment oracle on framework-matched D1 minima. Test: --export=ALL,ARGS="--limit 2 --n-jobs 2 --out d2a_test.jsonl"
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/recon_fit
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src
/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python -u d2a_chem_oracle.py ${ARGS:---n-jobs 32}
