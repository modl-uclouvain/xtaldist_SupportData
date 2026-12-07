#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --job-name=kcurr_eval
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_kcurr/kcurr_eval_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_kcurr/kcurr_eval_%j.err
# Old (K fixed at 16 by the persistent-workers bug) vs new (K curriculum 16->256) Wyckoff rankers,
# test split, identical negatives, K = 16 / 64 / 256.
set -uo pipefail
PY=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
D=/path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_kcurr
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
W=wyckoff
$PY -u $D/eval_k_compare.py --cache cache/test_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5 \
  --ckpt old=$W/checkpoints_wyckoff_ranker_v20261117/best_model.pt new=$W/checkpoints_wyckoff_ranker_v20261117_kcurr/best_model.pt \
  --out $D/eval_k200.json 2>&1 | grep -vE "it/s|s/it"
$PY -u $D/eval_k_compare.py --cache common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5 \
  --k 50 --k_lat 50 --comp_dim 30 \
  --ckpt old=$W/checkpoints_wyckoff_ranker_k50/best_model.pt new=$W/checkpoints_wyckoff_ranker_k50_kcurr/best_model.pt \
  --out $D/eval_k50.json 2>&1 | grep -vE "it/s|s/it"
