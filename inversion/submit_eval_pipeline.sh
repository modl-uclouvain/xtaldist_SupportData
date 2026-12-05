#!/bin/bash
## CPU version:
##SBATCH --partition=keira
## GPU version (uncomment):
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --mem-per-cpu=20000
#SBATCH --time=04:00:00
#SBATCH --job-name=eval_pipeline
#SBATCH --output=eval_pipeline_%j.out
#SBATCH --error=eval_pipeline_%j.err

echo "=== Full Pipeline Evaluation (CPU) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo ""

source /path/to/user_scratch/xtaldist_env/bin/activate

## GPU only:
module load CUDA cuDNN

cd /path/to/user_scratch/xtaldist_inv

echo "Python: $(which python3)"
# GPU check (uncomment for GPU):
echo "PyTorch CUDA: $(python3 -c 'import torch; print(torch.cuda.is_available())')"
echo ""

python3 -u eval_pipeline.py \
    --nsg_checkpoint ./n_sg/checkpoints_n_sg/best_model.pt \
    --wyckoff_checkpoint ./wyckoff/checkpoints_wyckoff_ranker/best_model.pt \
    --transport_checkpoint ./transport/checkpoints_transport/best_model.pt \
    --test_cache ./cache/test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5 \
    --top_n 5 \
    --top_sg 5 \
    --top_wyckoff 30 \
    --wyckoff_budget 750 \
    --budget_temp 2.0 \
    --budget_min 3 \
    --max_candidates 50000 \
    --limit 1000 \
    --n_show 20 \
    --device cuda #cpu ## change to cuda for GPU

echo ""
echo "Pipeline evaluation complete: $(date)"
