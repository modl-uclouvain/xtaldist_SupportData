#!/bin/bash
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=15000
#SBATCH --time=02:00:00
#SBATCH --job-name=i2_debug
#SBATCH --output=i2_debug_%j.out
#SBATCH --error=i2_debug_%j.err
#SBATCH --account=YOUR_SLURM_ACCOUNT

echo "=== I2 debug-gpu: pipeline reproducibility check ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo ""

PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:$PYTHONPATH

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv

echo "Python: $PYTHON"
echo "PyTorch CUDA: $($PYTHON -c 'import torch; print(torch.cuda.is_available(), torch.version.cuda)')"
echo "JAX devices: $($PYTHON -c 'import jax; print(jax.devices())')"
echo ""

CACHE=./cache/test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5
NSG=./n_sg/checkpoints_n_sg/best_model.pt
WYC=./wyckoff/checkpoints_wyckoff_ranker/best_model.pt
TRP=./transport/checkpoints_transport/best_model.pt

# Step 1: eval_pipeline --limit 20 (already done and correct; rerun for completeness)
echo "--- eval_pipeline --limit 20 ---"
$PYTHON -u eval_pipeline.py \
    --nsg_checkpoint $NSG \
    --wyckoff_checkpoint $WYC \
    --transport_checkpoint $TRP \
    --test_cache $CACHE \
    --top_n 5 \
    --top_sg 5 \
    --top_wyckoff 30 \
    --wyckoff_budget 750 \
    --budget_temp 2.0 \
    --budget_min 3 \
    --max_candidates 50000 \
    --limit 20 \
    --n_show 20 \
    --device cuda \
    --save_dir ./manneback_check/pipeline_eval

echo ""
echo "--- eval_pipeline_pruned --limit 5 ---"
# Step 2: eval_pipeline_pruned --limit 5
$PYTHON -u eval_pipeline_pruned.py \
    --nsg_checkpoint $NSG \
    --wyckoff_checkpoint $WYC \
    --transport_checkpoint $TRP \
    --test_cache $CACHE \
    --top_n 5 \
    --top_sg 5 \
    --lattice_threshold 0.05 \
    --wyckoff_base 30 \
    --wyckoff_multiplier 10 \
    --wyckoff_max 300 \
    --wyckoff_temp 1.0 \
    --top_k_reconstruct 25 \
    --limit 5 \
    --n_show 5 \
    --device cuda \
    --verbose \
    --save_dir ./manneback_check/pruned_pipeline

echo ""
echo "=== I2 debug complete: $(date) ==="
