#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b2_nulls
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=logs/b2_nulls_%j.out
#SBATCH --error=logs/b2_nulls_%j.err
# N2 null controls: CFTD with random / composition-only / plain-AMD identity channels.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$HERE"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python b2_nulls.py --n-jobs 12
