#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --job-name=t1_oracle
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/heldout/oracle/logs/fit_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/heldout/oracle/logs/fit_%j.err
# T1 step 2: oracle fit of the true Wyckoff candidate, 504 held-out-type rows, wide and x10.
# Resumable (t1_fit.jsonl, one line per row). Needs transport_true.pkl (submit_transport.sh).
# Test: sbatch -p debug -t 01:00:00 -c 4 --mem 16G --export=ALL,ARGS="--limit 4 --n-jobs 4 --out t1_test.jsonl" submit_fit.sh
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/heldout/oracle
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
  PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src
/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python -u t1_fit.py ${ARGS:---n-jobs 32}
