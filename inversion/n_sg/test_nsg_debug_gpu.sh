#!/bin/bash
#SBATCH --job-name=nsg_dbg
#SBATCH --partition=debug-gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=00:45:00
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/n_sg/nsg_debug_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/n_sg/nsg_debug_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh
conda activate orb_env
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/n_sg
python -c "import torch, h5py; assert torch.cuda.is_available(); print('GPU', torch.cuda.get_device_name(0))"

C=../common/cache
TMP=$(mktemp -d -p "$PWD" dbg_XXXX)
for EP in 2 3; do
  echo "=== canonical epochs=$EP ==="
  /usr/bin/time -f "wall %e s" python -u train_n_sg_canonical.py --limit 20000 --epochs $EP \
    --workers 6 --no_wandb --save_dir "$TMP/canon"
  echo "=== k50 epochs=$EP ==="
  /usr/bin/time -f "wall %e s" python -u train_n_sg.py --limit 20000 --epochs $EP \
    --k 50 --k_lat 50 --comp_dim 832 --batch_size 128 --workers 6 --no_wandb \
    --train_cache $C/train_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5 \
    --val_cache $C/val_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5 \
    --test_cache $C/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5 \
    --save_dir "$TMP/k50" 2>&1 | grep -v "it/s\]"
done
cat "$TMP/canon/config.json" | grep -E "r_dim|train_samples"
cat "$TMP/k50/config.json" | grep -E "r_dim|comp_dim|gauss_dim|train_samples"
rm -rf "$TMP"
echo PASS
