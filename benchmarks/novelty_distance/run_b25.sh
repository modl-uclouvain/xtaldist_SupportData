#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=00:20:00
#SBATCH --job-name=b25_smtol
#SBATCH --output=logs/b25_smtol_%j.out
#SBATCH --error=logs/b25_smtol_%j.err
# N25 (T5): StructureMatcher tolerance sensitivity of copy detection (b25_sm_tolerance.py).
# Relabels the 17,392 same-formula pairs with strict / default (control) / loose tolerances, then recomputes
# the AUC table from the N21 per-structure distances. N21 labels took 13 s on 32 cores (loose tolerances are
# slower); ceiling from the --limit test. Usage:
#   sbatch run_b25.sh   (full)    LIMIT=50 NBOOT=50 sbatch -p debug -t 00:20:00 run_b25.sh   (test)
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
cd "$HERE"
echo "Start: $(date)"
LIM=${LIMIT:+--limit $LIMIT}
for t in default strict loose; do
  python -u b25_sm_tolerance.py labels --tol $t --n-jobs 32 $LIM
done
python -u b25_sm_tolerance.py analyse $LIM --n-boot ${NBOOT:-1000}
echo "End: $(date)"
