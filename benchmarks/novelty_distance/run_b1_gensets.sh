#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b1_gensets
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=logs/b1_gensets_%j.out
#SBATCH --error=logs/b1_gensets_%j.err
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$HERE"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python gauss_featurize.py --n-jobs 16 \
  --only gen_xtalmet_mattergen gen_xtalmet_diffcsppp
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python b1_gensets_tnovd.py --scale lc --n-jobs 16
