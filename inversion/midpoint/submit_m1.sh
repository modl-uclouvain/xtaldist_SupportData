#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=00:30:00
#SBATCH --job-name=mid_m1
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.err
# M1 morph paths for the 50 L2 pairs (login test: 2 pairs in 19 s on 2 CPUs -> 50 pairs ~ 2 min on 32 CPUs).
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src
PY=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
$PY -W ignore -u m1_paths.py paths --n-jobs 32
$PY -W ignore -u m1_paths.py summarise > m1/summary_stdout.txt
