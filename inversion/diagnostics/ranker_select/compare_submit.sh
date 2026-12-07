#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:20:00
#SBATCH --job-name=ranker_cmp
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_select/cmp_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_select/cmp_%j.err
# 2000 rows, two paths; ~5 min ceiling incl. loading, +30% rounded to 20 (debug-gpu).
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd /path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_select
$PYTHON -u compare_eval.py
