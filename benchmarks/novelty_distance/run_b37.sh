#!/bin/bash
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=48:00:00
#SBATCH --job-name=b37
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/b37_%j.out

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$ND"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python b3_memorization_auc.py "$@" && \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python b3_memorization_auc.py --supercell-equiv "$@" && \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python b7_mode_collapse.py "$@"
