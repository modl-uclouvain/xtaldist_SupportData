#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_retrain/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_retrain/%x_%j.err
# I-h (COMPUTE_PLAN): N/SG model on the v20261117 k=200 caches with the lattice-parameter input zeroed
# (--ablate_lattice); otherwise identical to the n_sg retrain (61 epochs, fp32, batch 128).
# Measured n_sg: ~1.6 min/epoch -> ~1.7 h; ceiling +30% -> 2h15. Resumable from last.pt.
# Usage: sbatch --job-name=rt_<model> --time=HH:MM:SS [--dependency=...] submit_retrain.sh <n_sg|wyckoff|transport>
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
V=v20261117; C=cache; S=_full_mattervial_pca_d40_k200_klat200_compmattervial_${V}_cache.h5
CACHES="--train_cache $C/train$S --val_cache $C/val$S --test_cache $C/test$S"
$PYTHON -c "
import h5py, sys
for s in ('train', 'val', 'test'):
    c = h5py.File('$C/' + s + '$S', 'r')['cached'][:]
    if not c.all(): sys.exit(f'{s} cache incomplete: {int(c.sum())}/{len(c)}')
" || exit 1
case $MODEL in
  n_sg)      SCRIPT=n_sg/train_n_sg.py;                 DIR=n_sg/checkpoints_n_sg_${V}_nolattice;     EXTRA="--epochs 61 --batch_size 128 --workers 4 --ablate_lattice" ;;
  wyckoff)   SCRIPT=wyckoff/train_wyckoff_ranker.py;    DIR=wyckoff/checkpoints_wyckoff_ranker_${V}${DIRTAG:-};    EXTRA="--epochs 97 --batch_size 32 --workers 4"
             $PYTHON scripts/link_neg_caches.py train val test ;;
  transport) SCRIPT=transport/train_transport.py;       DIR=transport/checkpoints_transport_$V;       EXTRA="--epochs 42 --batch_size 64 --workers 2" ;;
esac
RESUME=""; [ -f $DIR/last.pt ] && RESUME="--resume $DIR/last.pt"
echo "$(date) $MODEL $RESUME"
$PYTHON -u $SCRIPT $CACHES $EXTRA --no_amp --no_wandb --save_dir $DIR $RESUME
