#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b10_sm
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --array=0-6
#SBATCH --output=logs/b10_sm_%A_%a.out
#SBATCH --error=logs/b10_sm_%A_%a.err
# D1: one task per generator (0-5) plus the noisy-supercell test (6).
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
cd "$HERE"
GENERATORS=(adit cdvae chemeleon diffcsp mattergen diffcsppp)
if [ "$SLURM_ARRAY_TASK_ID" -eq 6 ]; then
  OMP_NUM_THREADS=1 "$PY" b10_structurematcher.py --supercell-noise --n-jobs 32
elif [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
  OMP_NUM_THREADS=1 "$PY" b10_structurematcher.py --generator adit --n-jobs 32
else
  OMP_NUM_THREADS=1 "$PY" b10_structurematcher.py \
    --generator "${GENERATORS[$SLURM_ARRAY_TASK_ID]}" --n-jobs 32 --skip-noise
fi
