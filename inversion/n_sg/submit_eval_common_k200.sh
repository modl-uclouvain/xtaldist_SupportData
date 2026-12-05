#!/bin/bash
#SBATCH --job-name=eval_common_k200
#SBATCH --partition=debug-gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=20G
#SBATCH --time=00:30:00
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=eval_common_%j.log
#SBATCH --error=eval_common_%j.err

set -euo pipefail

PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/n_sg

echo "=== eval_common_subset_k200.py ==="
$PYTHON eval_common_subset_k200.py

echo "Done. Results in common_subset_eval_k200.json"
