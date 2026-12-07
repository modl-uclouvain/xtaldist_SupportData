#!/bin/bash
#SBATCH --job-name=e6_dedup
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=logs/e6_%j.out
#SBATCH --error=logs/e6_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate

python e6_alex_dedup.py --n-jobs 32
