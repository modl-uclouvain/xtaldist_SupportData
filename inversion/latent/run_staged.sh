#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%A_%a.err
# Generic staged run of the final decoder (S1b + S2, recovered cell and composition, wide search, 900 s) on
# row lists of a cache. Used for the held-out structure types (heldout/) and L3 (latent/l3_*).
#   CACHE   R_ext cache (.h5)                         PARQUET  ground-truth parquet (default: Alex-MP-20 test)
#   IDX     row-list prefix; cells are IDX<cell>.npy  CELLS    space-separated cell names (e.g. "unseen_N02 ...")
#   STATE   state root (shared by both recon configs) OUT      recon output root
#   RETR=1  retrieval initialiser in the recon stage  STAGE    nsg|rank (GPU loop over cells) | lattice|recon (CPU
#           array, task id -> CELLS[id])           LIMIT    rows per cell (tests)
# Resumable per row (state + records.jsonl).
# DECODER_FLAGS (optional, 2026-11-26): extra decoder flags, e.g. "--lattice_fixes --cell_check_either" (final decoder).
# NSG_CKPT, WYC_CKPT, TR_CKPT, RETR_INDEX (optional, v6 MP-20 stream): other decoder checkpoints and retrieval index;
#   defaults are the final Alex-MP-20 k = 50 models and common/cache/retrieval_index_k50.pkl.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} JAX_PLATFORMS=cpu
: "${CACHE:?}" "${IDX:?}" "${CELLS:?}" "${STATE:?}" "${STAGE:?}"
read -r -a CL <<< "$CELLS"
EXTRA=""; [ "${RETR:-0}" = 1 ] && EXTRA="--retrieval_index ${RETR_INDEX:-common/cache/retrieval_index_k50.pkl}"
[ -n "${PARQUET:-}" ] && EXTRA="$EXTRA --parquet_path $PARQUET"
cell () {  # $1 cell, $2 device
  local C=$1 DEV=$2
  local SAVE=$STATE/$C; [ "$STAGE" = recon ] && SAVE=${OUT:?set OUT for recon}/$C
  $PYTHON -u eval_pipeline_pruned.py \
    --nsg_checkpoint ${NSG_CKPT:-n_sg/checkpoints_n_sg_k50/best_model.pt} \
    --wyckoff_checkpoint ${WYC_CKPT:-wyckoff/checkpoints_wyckoff_ranker_k50_kcurr/best_model.pt} \
    --transport_checkpoint ${TR_CKPT:-transport/checkpoints_transport_k50/best_model.pt} \
    --test_cache $CACHE \
    --top_n 5 --top_sg 5 --device $DEV --lattice_threshold 0.05 --wyckoff_base 30 \
    --wyckoff_multiplier 10 --wyckoff_max 300 --wyckoff_temp 1.0 --top_k_reconstruct 25 \
    --n_show 0 --timeout_s 900 --composition_source recovered --stage $STAGE \
    --state_dir $STATE/$C/state --lattice_source recovered --wide_search \
    --exact_stop 1e-3 --extend_k 5 --no_refit --extend_exact_only --chem_scorer featuriser ${DECODER_FLAGS:-} $EXTRA \
    --indices ${IDX}$C.npy ${LIMIT:+--limit $LIMIT} --save_dir $SAVE
}
if [ "$STAGE" = nsg ] || [ "$STAGE" = rank ]; then
  export LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-}; export LD_PRELOAD=$OV/libcudnn.so.9
  $PYTHON -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no CUDA"; exit 1; }
  for C in "${CL[@]}"; do
    [ -s ${IDX}$C.npy ] || continue
    echo "== $STAGE $C"; cell $C cuda 2>&1 | grep -vE "it/s|s/it|Warning|warn" | tail -2
  done
else
  C=${CL[$SLURM_ARRAY_TASK_ID]}
  $PYTHON -c "import numpy,sys; sys.exit(0 if len(numpy.load('${IDX}$C.npy')) else 1)" || { echo "empty $C"; exit 0; }
  cell $C cpu
fi
