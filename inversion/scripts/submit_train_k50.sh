#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_retrain/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_retrain/%x_%j.err
# Train the Wyckoff ranker / transport head on the R_ext k=50 caches (NMF-30 composition, Pettifor Gaussian).
# Usage: sbatch --job-name=k50_<model> --time=HH:MM:SS submit_train_k50.sh <wyckoff|transport>  (N/SG k=50 exists: n_sg/checkpoints_n_sg_k50)
# Epochs = epochs run by the July checkpoints (n_sg 61, ranker 97, transport 42); no early stopping,
# best_model.pt is the best-validation epoch. Resumable: restarts from <save_dir>/last.pt (written
# every epoch); chain chunks with --dependency=afterany:<previous>.
# fp32 (--no_amp): under fp16 autocast the ranker's context_proj output exceeds the fp16 range
# within the first epoch on Lucia, for the July cache as well (diagnostics/ranker_nan, job 17049388).
set -euo pipefail
MODEL=$1
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
$PYTHON -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no CUDA"; exit 1; }
V=k50; C=common/cache; S=_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5
CACHES="--train_cache $C/train$S --val_cache $C/val$S --test_cache $C/test$S"
$PYTHON -c "
import h5py, sys
for s in ('train', 'val', 'test'):
    c = h5py.File('$C/' + s + '$S', 'r')['cached'][:]
    if not c.all(): sys.exit(f'{s} cache incomplete: {int(c.sum())}/{len(c)}')
" || exit 1
case $MODEL in
  wyckoff)   SCRIPT=wyckoff/train_wyckoff_ranker.py;    DIR=wyckoff/checkpoints_wyckoff_ranker_${V}${DIRTAG:-};    EXTRA="--epochs ${EPOCHS:-97} --batch_size 32 --workers 4 --k 50 --k_lat 50 --comp_dim 30 ${LIMIT:+--limit $LIMIT}"
             ;;
  transport) SCRIPT=transport/train_transport.py;       DIR=transport/checkpoints_transport_${V}${DIRTAG:-};       EXTRA="--epochs ${EPOCHS:-42} --batch_size 64 --workers 2 --k 50 --k_lat 50 --comp_dim 30 ${LIMIT:+--limit $LIMIT}" ;;
esac
RESUME=""; [ -f $DIR/last.pt ] && RESUME="--resume $DIR/last.pt"
echo "$(date) $MODEL $RESUME"
$PYTHON -u $SCRIPT $CACHES $EXTRA --no_amp --no_wandb --save_dir $DIR $RESUME
