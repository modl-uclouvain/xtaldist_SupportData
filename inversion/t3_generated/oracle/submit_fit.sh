#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --job-name=t3_oracle
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/t3_generated/oracle/logs/fit_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/t3_generated/oracle/logs/fit_%j.err
# T3 oracle step 2: oracle fit of the true Wyckoff candidate, 450 generated rows, wide and x10.
# Resumable (t3o_fit.jsonl, one line per row). Needs transport_true.pkl (submit_transport.sh).
# Test: sbatch -p debug -t 01:00:00 -c 4 --mem 16G --export=ALL,ARGS="--limit 4 --n-jobs 4 --out t3o_test.jsonl" submit_fit.sh
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/t3_generated/oracle
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
  PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src
/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python -u t3o_fit.py ${ARGS:---n-jobs 32}
