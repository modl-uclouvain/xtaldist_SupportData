#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --output=logs/b13_energy_%j.out
#SBATCH --error=logs/b13_energy_%j.err
# N13 GPU step: MACE-MP-0b3 single points (~35k structures) and relaxations (6 x 500 + 500 test).
# Measured (debug-gpu test, job 17082343): single point 0.03 s/structure; relaxation 0.4-3.6 s/structure
# (mean ~2.2 s) -> ~20 min + ~2 h for the full run; ceiling ~2.3 h, +30% -> 3 h.
# Usage: sbatch --time=HH:MM:SS [--partition=debug-gpu] run_b13_energy.sh [extra args, e.g. --limit 20 --tag _test]
# Resumable per chunk (data/n13_full<tag>/C/); resubmit after a timeout.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd "$HERE"
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no CUDA"; exit 1; }
echo "Start: $(date)"
( sleep 240; nvidia-smi --query-compute-apps=pid,used_memory --format=csv ) &
OMP_NUM_THREADS=4 python -u b13_energy.py "$@"
echo "End: $(date)"
