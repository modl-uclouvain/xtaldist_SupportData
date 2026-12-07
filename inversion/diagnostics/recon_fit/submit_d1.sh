#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=10:00:00
#SBATCH --job-name=d1_fit
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/recon_fit/d1_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/recon_fit/d1_%j.err
# D1 (COMPUTE_PLAN 2026-11-25): 134 coords failures + 30 controls of the S2 run, settings wide and x10,
# every local minimum kept. Resumable (d1_fit.jsonl, one line per row). Test: sbatch -p debug -t 01:00:00
# --export=ALL,ARGS="--limit 3 --n-jobs 3 --out d1_test.jsonl" submit_d1.sh
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/recon_fit
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
  PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src
/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python -u d1_fit.py ${ARGS:---n-jobs 32}
