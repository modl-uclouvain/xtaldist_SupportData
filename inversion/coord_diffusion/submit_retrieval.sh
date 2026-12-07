#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=01:30:00
#SBATCH --job-name=retr_eval
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/coord_diffusion/retr_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/coord_diffusion/retr_%j.err
# Retrieval initialiser on the D1/D1b rows: seeds, then the same polish + chemistry + full match as for diffusion.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/coord_diffusion
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" \
  PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src
PY=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
[ -f runs/retrieval/seeds_d1.pkl ] || $PY -u retrieval_seeds.py --out runs/retrieval/seeds_d1.pkl --n-jobs 64
$PY -u d4_eval.py --seeds runs/retrieval/seeds_d1.pkl --out runs/retrieval/eval_d1.jsonl --n-jobs 64
