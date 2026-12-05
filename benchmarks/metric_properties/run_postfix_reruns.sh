#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=postfix_reruns
#SBATCH --cpus-per-task=64
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --output=postfix_%j.log
#SBATCH --error=postfix_%j.err
# ---------------------------------------------------------------------------
# Reruns required by the 1-D site-embedding normalisation fix (io.py):
# production Pettifor now yields raw 1-D site embeddings, making the
# AMD_chem and Gaussian channels live for 1-D embeddings.
#   e2_continuity        chem AMD on/off continuity (was dead channel)
#   e4_degeneracy        8,516 antistructure pairs, gauss margins now live
#   e4_exact_degeneracies T1/T2 block-attribution tables
#   e4_assignment_collisions --embedding pettifor (production now == raw)
#   e8_hierarchy         pettifor + deployed Rext mix reruns
# ---------------------------------------------------------------------------
set -euo pipefail

HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SRC="$HERE/../../src"
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
NJ="${SLURM_CPUS_PER_TASK:-64}"
export ALEX_MP20_DIR=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/data/alex_mp_20

cd "$HERE"

echo "=== e2_continuity ==="
PYTHONPATH="$SRC" OMP_NUM_THREADS=1 "$PY" e2_continuity.py \
    --n-structures 1000 --n-seeds 20 --k 100 --k-lat 100 \
    --gaussian-subsample 200 --dilation-structures 1000 \
    --shell-tol-sweep --n-jobs "$NJ"

echo "=== e4_degeneracy ==="
PYTHONPATH="$SRC" OMP_NUM_THREADS=1 "$PY" e4_degeneracy.py \
    --splits train val test --k 100 --k-lat 100 --n-jobs "$NJ"

echo "=== e4_exact_degeneracies ==="
PYTHONPATH="$SRC" OMP_NUM_THREADS=1 "$PY" e4_exact_degeneracies.py \
    --k 100 --k-lat 100

echo "=== e4_assignment_collisions (pettifor) ==="
PYTHONPATH="$SRC" OMP_NUM_THREADS=1 "$PY" e4_assignment_collisions.py \
    --embedding pettifor --n-jobs "$NJ" \
    --out "$HERE/figures/e4_assignment_collisions_postfix"

echo "=== e8_hierarchy pettifor ==="
PYTHONPATH="$SRC" OMP_NUM_THREADS=1 "$PY" e8_hierarchy.py \
    --embedding pettifor --splits train --n-families 100 --n-reps 3 \
    --k 50 --n-boot 4000 --n-jobs "$NJ" --skip-worked-example --tag "_postfix"

echo "=== e8_hierarchy deployed rext mix ==="
PYTHONPATH="$SRC" OMP_NUM_THREADS=1 "$PY" e8_hierarchy.py \
    --embedding mattervial_pca --pca-dim 15 --gaussian-embedding pettifor \
    --splits train --n-families 100 --n-reps 3 --k 50 --n-boot 4000 \
    --n-jobs "$NJ" --skip-worked-example --tag "_deployed_rext_postfix"

echo "all postfix reruns done"
