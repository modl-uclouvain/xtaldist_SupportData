#!/bin/bash
#SBATCH --job-name=nsg_canon
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/train_nsg_canonical_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/train_nsg_canonical_%j.err

# Resumable: rerun this script to continue from checkpoints_n_sg_canonical/last.pt
set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

source /path/to/user_home/miniconda3/etc/profile.d/conda.sh
conda activate orb_env
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/n_sg

python -u train_n_sg_canonical.py \
  --epochs 100 \
  --batch_size 256 \
  --workers 6 \
  --no_wandb
