#!/bin/bash
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --job-name=b2_cftd
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/b2_%j.out
set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$ND"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python b2_cftd_r.py --dataset mp20 \
  --feats-dir data/features/b2_mp20 --gen-glob "*.parquet" "$@"
