#!/bin/bash
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=15000
#SBATCH --time=00:30:00
#SBATCH --job-name=i4_1_nsg
#SBATCH --output=i4_1_nsg_%j.out
#SBATCH --error=i4_1_nsg_%j.err
#SBATCH --account=YOUR_SLURM_ACCOUNT
# I4.1: N/SG classifier on the full k=200 test cache (retrained v20261117 model, rebuilt test cache).
# Ceiling ~15 min (inference only, ~68k rows); +30% rounded = 30 min (debug-gpu cap).
set -euo pipefail
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
$PYTHON -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no CUDA"; exit 1; }
$PYTHON -u n_sg/eval_n_sg.py \
    --checkpoint n_sg/checkpoints_n_sg_v20261117/best_model.pt \
    --val_cache cache/test_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5 \
    --batch_size 512 --n_show 0 --device cuda \
    --output n_sg/checkpoints_n_sg_v20261117/test_metrics_full.json
