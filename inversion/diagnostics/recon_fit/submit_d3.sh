#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --job-name=d3_basin
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/recon_fit/d3_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/recon_fit/d3_%j.err
# D3: basin radius of the true geometry + retrieval initialiser (D1 rows). Test: --export=ALL,ARGS="--limit 2 --n-jobs 2 --out d3_test.jsonl"
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/recon_fit
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src
/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python -u d3_basin.py ${ARGS:---n-jobs 32}
