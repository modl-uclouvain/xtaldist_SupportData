#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --job-name=diag_ranker
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_nan/diag_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_nan/diag_%j.err
# Ranker NaN diagnostic: 4 variants x up to 6 epochs (~2 min/epoch measured) -> ceiling ~60 min, +30% -> 1:20, rounded 1:30.
# Each variant writes its own JSON after every epoch.
set -uo pipefail
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd /path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_nan
for v in A_rebuilt_unreduced_amp D_july_amp B_rebuilt_unreduced_fp32 C_rebuilt_niggli_amp; do
  echo "=== $v $(date +%T)"; $PYTHON -u diag_ranker_nan.py --variant $v
done
