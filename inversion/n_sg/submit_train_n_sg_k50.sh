#!/bin/bash
#SBATCH --job-name=nsg_k50
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=14:00:00
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/train_nsg_k50_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/train_nsg_k50_%j.err

# R_ext k=50 as paper R_full: PCA-15 chem AMD, NMF-30 comp, 5-sigma Pettifor Gaussian (187-d); rows with failed lattice recovery skipped. Resumable from checkpoints_n_sg_k50/last.pt
set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TQDM_DISABLE=1

source /path/to/user_home/miniconda3/etc/profile.d/conda.sh
conda activate orb_env
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/n_sg

C=../common/cache
python -u train_n_sg.py \
  --train_cache $C/train_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5 \
  --val_cache $C/val_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5 \
  --test_cache $C/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5 \
  --save_dir ./checkpoints_n_sg_k50 \
  --k 50 --k_lat 50 --comp_dim 30 \
  --batch_size 128 --epochs 100 --lr 1e-3 --dropout 0.1 \
  --workers 6 --no_wandb
