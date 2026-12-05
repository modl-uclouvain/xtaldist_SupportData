#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --mem-per-cpu=20000
#SBATCH --time=03:00:00
#SBATCH --job-name=pruned_pipeline
#SBATCH --output=pruned_pipeline_%j.out
#SBATCH --error=pruned_pipeline_%j.err

echo "=== Pruned Pipeline Evaluation (GPU + JAX) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo ""

source /path/to/user_scratch/xtaldist_env/bin/activate

module load CUDA cuDNN

cd /path/to/user_scratch/xtaldist_inv

echo "Python: $(which python3)"
echo "PyTorch CUDA: $(python3 -c 'import torch; print(torch.cuda.is_available())')"
echo "JAX devices: $(python3 -c 'import jax; print(jax.devices())')"
echo ""

python3 -u eval_pipeline_pruned.py \
    --nsg_checkpoint ./n_sg/checkpoints_n_sg/best_model.pt \
    --wyckoff_checkpoint ./wyckoff/checkpoints_wyckoff_ranker/best_model.pt \
    --transport_checkpoint ./transport/checkpoints_transport/best_model.pt \
    --test_cache ./cache/test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5 \
    --top_n 5 \
    --top_sg 5 \
    --lattice_threshold 0.05 \
    --wyckoff_base 30 \
    --wyckoff_multiplier 10 \
    --wyckoff_max 300 \
    --wyckoff_temp 1.0 \
    --top_k_reconstruct 25 \
    --limit 100 \
    --n_show 100 \
    --device cuda \
    --verbose

echo ""
echo "Pruned pipeline evaluation complete: $(date)"
