#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%A_%a.err
# L2 decoded interpolation (COMPUTE_PLAN_20261121.md): interpolated R_ext (latent/l2_make_cache.py) through the full
# staged pipeline, final decoder
# (S1b + S2 + retrieval, recovered cell, wide search, 900 s). Stages in order nsg -> lattice -> rank -> recon.
#   STAGE=nsg|rank  : GPU, one job looping over all (SIGMA, N) cells
#   STAGE=lattice|recon : CPU array, task t = chunk 0..9 of the 250 rows (latent/l2/l2_idx_c<t>.npy)
# Optional: CHUNKS="0" LIMIT=2 for tests. Resumable per row (state + records.jsonl).
# DECODER_FLAGS (optional, 2026-11-26): extra decoder flags, e.g. "--lattice_fixes --cell_check_either" (final decoder).
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} JAX_PLATFORMS=cpu
read -r -a CH <<< "${CHUNKS:-0 1 2 3 4 5 6 7 8 9}"
OUTROOT=${OUTROOT:-latent/results_l2}
# RETR=0: coordinate search alone (no retrieval initialiser)
if [ "${RETR:-1}" = 1 ]; then RETR_FLAG="--retrieval_index common/cache/retrieval_index_k50.pkl"; else RETR_FLAG=""; fi
cell () {  # $1 chunk, $2 device
  local C=$1 DEV=$2
  local D=$OUTROOT/c$C
  $PYTHON -u eval_pipeline_pruned.py \
    --nsg_checkpoint n_sg/checkpoints_n_sg_k50/best_model.pt \
    --wyckoff_checkpoint wyckoff/checkpoints_wyckoff_ranker_k50_kcurr/best_model.pt \
    --transport_checkpoint transport/checkpoints_transport_k50/best_model.pt \
    --test_cache latent/l2/l2_cache.h5 --parquet_path latent/l2/l2_gt.parquet \
    --top_n 5 --top_sg 5 --device $DEV --lattice_threshold 0.05 --wyckoff_base 30 \
    --wyckoff_multiplier 10 --wyckoff_max 300 --wyckoff_temp 1.0 --top_k_reconstruct 25 \
    --n_show 0 --timeout_s 900 --composition_source recovered --stage $STAGE \
    --state_dir $D/state --lattice_source recovered --wide_search \
    --exact_stop 1e-3 --extend_k 5 --no_refit --extend_exact_only --chem_scorer featuriser ${DECODER_FLAGS:-} \
    ${RETR_FLAG} \
    --indices latent/l2/l2_idx_c$C.npy ${LIMIT:+--limit $LIMIT} --save_dir $D
}
if [ "$STAGE" = nsg ] || [ "$STAGE" = rank ]; then
  export LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-}; export LD_PRELOAD=$OV/libcudnn.so.9
  $PYTHON -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no CUDA"; exit 1; }
  for C in "${CH[@]}"; do
    echo "== $STAGE chunk=$C"; cell $C cuda 2>&1 | grep -vE "it/s|s/it|Warning|warn" | tail -2
  done
else
  cell ${CH[$SLURM_ARRAY_TASK_ID]} cpu
fi
