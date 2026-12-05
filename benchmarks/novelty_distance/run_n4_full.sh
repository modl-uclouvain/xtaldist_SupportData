#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=n4_full
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=n4_full_%j.log
#SBATCH --error=n4_full_%j.err
# N4 FPS stratification with f_R + all four learned featurisers, both scales.
# b4_fps_stratification.py now refuses to run without the learned features
# and refuses to overwrite outputs that contain more descriptors.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
cd "$HERE"
for SCALE in lc a0; do
  echo "=== b4_fps_stratification --scale $SCALE ==="
  OMP_NUM_THREADS=1 "$PY" b4_fps_stratification.py --scale "$SCALE" --n-jobs 16 \
    --learned-features data/features/b4_learned_v2.parquet
done
