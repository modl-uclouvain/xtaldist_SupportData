#!/bin/bash
## CPU version:
#SBATCH --partition=keira
## GPU version (uncomment):
##SBATCH --partition=gpu
##SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --mem-per-cpu=20000
#SBATCH --time=00:30:00
#SBATCH --job-name=eval_transport
#SBATCH --output=eval_transport_%j.out
#SBATCH --error=eval_transport_%j.err

echo "=== Transport Model Evaluation (CPU) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo ""

source /path/to/user_scratch/xtaldist_env/bin/activate

## GPU only:
##module load CUDA cuDNN

cd /path/to/user_scratch/xtaldist_inv/transport

echo "Python: $(which python3)"
## GPU check (uncomment for GPU):
##echo "PyTorch CUDA: $(python3 -c 'import torch; print(torch.cuda.is_available())')"
echo ""

python3 -u eval_transport.py \
    --checkpoint ./checkpoints_transport/best_model.pt \
    --val_cache ../cache/val_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5 \
    --batch_size 64 \
    --limit 10 \
    --n_show 10 \
    --device cpu  ## change to cuda for GPU

echo ""
echo "Transport evaluation complete: $(date)"
