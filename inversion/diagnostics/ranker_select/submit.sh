#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --job-name=ranker_select
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_select/sel_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_select/sel_%j.err
# 15 checkpoint evaluations x 2 splits x 2000 rows. Unmeasured; estimate ~1 min each -> ~30 min, +30% -> 40, rounded 1h.
# Results are written after every evaluation.
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd /path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_select
$PYTHON -u ranker_select.py
