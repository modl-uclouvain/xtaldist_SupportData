#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=n5_full
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=n5_full_%j.log
#SBATCH --error=n5_full_%j.err
# N5 polymorph stability incl. MACE column, both scales.
# b5 now refuses to run without MACE features and refuses to
# overwrite outputs that contain more distance columns.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
cd "$HERE"
for SCALE in lc a0; do
  echo "=== b5_polymorph_stability --scale $SCALE ==="
  OMP_NUM_THREADS=1 "$PY" b5_polymorph_stability.py --scale "$SCALE" --n-jobs 16 \
    --mace-features data/features/t5_3_pairs.parquet
done
