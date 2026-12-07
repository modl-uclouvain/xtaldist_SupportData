#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=00:30:00
#SBATCH --job-name=ranker_select_kcurr
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_select/sel_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_select/sel_%j.err
# 8 checkpoint evaluations x 2 splits x 2000 rows; measured ~10 s each (sel_17062595) -> ~5 min with loading; 30 min.
# Results are written after every evaluation.
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd /path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_select
$PYTHON -u ranker_select.py --sets k200_kcurr k50_kcurr --out ranker_select_kcurr.json
