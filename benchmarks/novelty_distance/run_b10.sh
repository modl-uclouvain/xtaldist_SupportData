#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b10_sm
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=b10_sm_%j.log
#SBATCH --error=b10_sm_%j.err
# D1 — StructureMatcher vs R head-to-head.
# Runs all four existing generators sequentially (noise test on the first).
# Extend GENERATORS below once mattergen/diffcsppp gen sets are prepared.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
cd "$HERE"

GENERATORS=(adit cdvae chemeleon diffcsp)
FIRST=1
for GEN in "${GENERATORS[@]}"; do
  echo "=== b10_structurematcher --generator $GEN ==="
  if [ $FIRST -eq 1 ]; then
    OMP_NUM_THREADS=1 "$PY" b10_structurematcher.py --generator "$GEN" --n-jobs 32
    FIRST=0
  else
    OMP_NUM_THREADS=1 "$PY" b10_structurematcher.py --generator "$GEN" --n-jobs 32 \
      --skip-noise
  fi
done
