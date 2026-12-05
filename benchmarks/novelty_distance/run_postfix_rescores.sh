#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=postfix_rescores
#SBATCH --cpus-per-task=16
#SBATCH --mem=230G
#SBATCH --time=08:00:00
#SBATCH --output=postfix_rescores_%j.log
#SBATCH --error=postfix_rescores_%j.err
# ---------------------------------------------------------------------------
# Phase 2 after the 1-D normalisation fix: patch rext_cache last-5 with the
# new a0-scaled g sidecars, then rerun every scoring script that consumes
# f_R+gauss / Rext rows.  Both a0 and lc variants where the script supports
# --scale (the paper reports the lc convention; a0 files kept in sync).
# ---------------------------------------------------------------------------
set -euo pipefail

HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
NJ=8          # each scoring worker materialises a ~0.8-3 GB cost matrix
cd "$HERE"

echo "=== patch rext_cache last-5 ==="
"$PY" patch_rext_gauss.py

for SCALE in lc a0; do
  echo "=== b1_rescore --scale $SCALE ==="
  OMP_NUM_THREADS=1 "$PY" b1_rescore.py --scale "$SCALE" --n-jobs "$NJ"
  echo "=== b2_rescore --scale $SCALE ==="
  OMP_NUM_THREADS=1 "$PY" b2_rescore.py --scale "$SCALE" --n-jobs "$NJ"
  echo "=== b3_rescore --scale $SCALE ==="
  OMP_NUM_THREADS=1 "$PY" b3_rescore.py --scale "$SCALE"
  echo "=== b5_polymorph_stability --scale $SCALE ==="
  OMP_NUM_THREADS=1 "$PY" b5_polymorph_stability.py --scale "$SCALE" --n-jobs "$NJ" \
    --mace-features data/features/t5_3_pairs.parquet
  echo "=== b1_gensets_nov --scale $SCALE ==="
  OMP_NUM_THREADS=1 "$PY" b1_gensets_nov.py --scale "$SCALE" --n-jobs "$NJ"
  echo "=== b1_gensets_tnovd --scale $SCALE ==="
  OMP_NUM_THREADS=1 "$PY" b1_gensets_tnovd.py --scale "$SCALE" --n-jobs "$NJ"
  echo "=== b4_fps_stratification --scale $SCALE ==="
  OMP_NUM_THREADS=1 "$PY" b4_fps_stratification.py --scale "$SCALE" --n-jobs "$NJ" \
    --learned-features data/features/b4_learned_v2.parquet
  echo "=== b7_mode_collapse --scale $SCALE ==="
  OMP_NUM_THREADS=1 "$PY" b7_mode_collapse.py --scale "$SCALE" --n-jobs "$NJ"
done

echo "=== b5_blocks --scale both ==="
OMP_NUM_THREADS=1 "$PY" b5_blocks.py --scale both --n-jobs "$NJ"

echo "=== b6_rescore_learned ==="
OMP_NUM_THREADS=1 "$PY" b6_rescore_learned.py

echo "=== b9_e14_novelty_gaps ==="
OMP_NUM_THREADS=1 "$PY" b9_e14_novelty_gaps.py --scale lc --n-jobs "$NJ"

echo "=== e14_pyxtal_novel ==="
OMP_NUM_THREADS=1 "$PY" e14_pyxtal_novel.py --n-jobs "$NJ"

echo "all postfix rescores done"
