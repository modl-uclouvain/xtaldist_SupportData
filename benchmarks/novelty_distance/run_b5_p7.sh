#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b5_p7
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/b5_p7_%j.out
#SBATCH --error=logs/b5_p7_%j.err
# P7: dual-variant grouped CV (featurises ~2k pair structures at two scales) + memorisation AUC of
# R_w / R_stab / R_stab^dual on the n3 sets (cdist 5k x 20k). Unmeasured; ceiling 45 min.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd "$HERE"
echo "Start: $(date)"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u b5_p7.py --n-jobs 32 "$@"
echo "End: $(date)"
