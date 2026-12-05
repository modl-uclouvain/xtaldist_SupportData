#!/bin/bash
#SBATCH --partition=debug-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --gpus=1
#SBATCH --time=2:00:00
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --job-name=train_wyckoff
#SBATCH --output=train_wyckoff_%j.out

echo "=== Wyckoff Ranker Training (GPU) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo ""

source /path/to/user_home/miniconda3/etc/profile.d/conda.sh
conda activate orb_env

module purge
module load EasyBuild/2024a CUDA/12.6.0 cuDNN/9.5.0.50-CUDA-12.6.0
export OMP_NUM_THREADS=1; export MKL_NUM_THREADS=1; export NUMEXPR_NUM_THREADS=1; export VECLIB_MAXIMUM_THREADS=1

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/wyckoff

echo "Python: $(which python3)"
echo "PyTorch CUDA: $(python3 -c 'import torch; print(torch.cuda.is_available())')"
echo ""

python3 -u train_wyckoff_ranker.py \
    --train_cache ../cache/train_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5 \
    --val_cache ../cache/val_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5 \
    --test_cache ../cache/test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5 \
    --save_dir ./checkpoints_wyckoff_ranker \
    --k 200 --k_lat 200 \
    --comp_dim 832 \
    --batch_size 32 \
    --epochs 100 \
    --lr 1e-3 \
    --dropout 0.1 \
    --workers 4

echo ""
echo "Wyckoff ranker training complete: $(date)"
