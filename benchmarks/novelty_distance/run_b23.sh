#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --job-name=b23
#SBATCH --output=logs/b23_%x_%j.out
#SBATCH --error=logs/b23_%x_%j.err
# N23 controlled mixtures. relabel: exhaustive same-formula StructureMatcher on the 35k MACE-relaxed structures
# (~17k pairs, b21 labels took 1 min). mix: 3 x 11 x 5 = 165 mixtures of 1,000, two exact OT solves each
# (1,000 x 20,000 and 1,000 x ~10,000); walltime from the --limit-f test.
# Usage: sbatch run_b23.sh relabel [--limit 50] ; sbatch run_b23.sh mix [--limit 50 --limit-f 2 --n-draw 2]
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$HERE"
echo "Start: $(date)"
python -u b23_mixtures.py "$@" --n-jobs 32
echo "End: $(date)"
