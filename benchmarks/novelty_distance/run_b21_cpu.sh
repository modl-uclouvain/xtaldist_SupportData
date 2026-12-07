#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --job-name=b21_cpu
#SBATCH --output=logs/b21_cpu_%j.out
#SBATCH --error=logs/b21_cpu_%j.err
# N21 CPU stages: exhaustive StructureMatcher labels (17,392 same-formula pairs) and AMD/PDD distances
# for the same pairs. Ceiling set from the --limit 50 test (see COMPUTE_PLAN). Usage:
#   sbatch run_b21_cpu.sh            (full)      sbatch -p debug -t 00:30:00 run_b21_cpu.sh --limit 50
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
cd "$HERE"
echo "Start: $(date)"
python -u b21_copy_exhaustive.py labels --n-jobs 32 "$@"
python -u b21_copy_exhaustive.py geom --n-jobs 32 "$@"
echo "End: $(date)"
