#!/bin/bash
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=60G
###SBATCH --gpus=1
#SBATCH --time=10:00:00
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=train_%j.out

echo "=== Discrete Profiler Training ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo ""

source /path/to/user_home/miniconda3/etc/profile.d/conda.sh
conda activate orb_env

module purge
module load EasyBuild/2024a CUDA/12.6.0 cuDNN/9.5.0.50-CUDA-12.6.0
export OMP_NUM_THREADS=1; export MKL_NUM_THREADS=1; export NUMEXPR_NUM_THREADS=1; export VECLIB_MAXIMUM_THREADS=1

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv

echo "Python: $(which python3)"
echo "PyTorch CUDA: $(python3 -c 'import torch; print(torch.cuda.is_available())')"
echo ""

# Pre-build the cache for all splits (uses the same 40D MatterVial PCA defaults as train.py)
python -u rebuild_cache.py --chem_dim 40 --embedding mattervial_pca --embedding_composition mattervial

# Run the training (defaults to chem_dim=40, mattervial_pca)
# python -u train.py --save_dir ./checkpoints

# To resume training, use:
# python -u train.py --resume ./checkpoints/checkpoint_latest.pt --save_dir ./checkpoints

echo ""
echo "Training complete: $(date)"
