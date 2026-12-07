#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=230G
#SBATCH --time=03:00:00
#SBATCH --job-name=cd_extract
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/coord_diffusion/extract_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/coord_diffusion/extract_%j.err
# Free-Wyckoff-parameter labels (all equivalent representations) for train/val/test. Resumable per chunk.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/coord_diffusion
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src
PY=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
for s in val test train; do $PY -u extract_dataset.py --split $s --n-jobs 128; done
