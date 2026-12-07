#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=00:45:00
#SBATCH --job-name=retrain_dbg2
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/retrain_dbg2_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/retrain_dbg2_%j.err
# Debug for retraining the three tripartite models on the rebuilt (v20261117) k=200 caches.
# Uses test cache as train set, 20000 rows, 1 epoch: catches dim errors and measures throughput.
set -euo pipefail
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
$PYTHON -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no CUDA"; exit 1; }
$PYTHON scripts/link_neg_caches.py val test
C=cache; S=_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5
COMMON="--train_cache $C/test$S --val_cache $C/val$S --test_cache $C/test$S --limit 20000 --epochs 1 --no_wandb --workers 4"
for m in "n_sg/train_n_sg.py" "wyckoff/train_wyckoff_ranker.py" "transport/train_transport.py"; do
  name=$(basename $m .py); echo "=== $name $(date +%T)"; T0=$(date +%s)
  /usr/bin/time -v $PYTHON -u $m $COMMON --save_dir debug_retrain2/$name 2>&1 | grep -vE "^\s+(Page|Volun|Invol|Swaps|File sys|Socket|Signals|Average|Exit|Minor|Major|Percent|System time|User time|Command)" | tail -25
  echo "ELAPSED_S $name $(( $(date +%s) - T0 ))"
done
