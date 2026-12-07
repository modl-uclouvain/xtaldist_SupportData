#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_t2/%x_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_t2/%x_%A_%a.err
# T2 (candidate breadth). Copy of latent/run_staged.sh with the candidate-breadth parameters configurable.
#   CACHE, PARQUET, IDX, CELLS, STATE, OUT, RETR, STAGE, LIMIT   as in latent/run_staged.sh
#   TOP_N, TOP_SG   classes of N and of SG kept; pairs = TOP_N x TOP_SG           (final decoder: 5, 5)
#           (runs heldout/wide/eval_wide.py, which decouples the two; the shared pipeline uses --top_n for both)
#   WBASE, WMULT, WMAX   Wyckoff budget per (N, SG) pair = min(WMAX, WBASE + WMULT * N) (final: 30, 10, 300)
#   TOPK    candidates reconstructed (--top_k_reconstruct)                         (final: 25)
# Resumable per row (state + records.jsonl).
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} JAX_PLATFORMS=cpu
: "${CACHE:?}" "${IDX:?}" "${CELLS:?}" "${STATE:?}" "${STAGE:?}"
TOP_N=${TOP_N:-5} TOP_SG=${TOP_SG:-${TOP_N:-5}} WBASE=${WBASE:-30} WMULT=${WMULT:-10} WMAX=${WMAX:-300} TOPK=${TOPK:-25}
read -r -a CL <<< "$CELLS"
EXTRA=""; [ "${RETR:-0}" = 1 ] && EXTRA="--retrieval_index common/cache/retrieval_index_k50.pkl"
[ -n "${PARQUET:-}" ] && EXTRA="$EXTRA --parquet_path $PARQUET"
cell () {  # $1 cell, $2 device
  local C=$1 DEV=$2
  local SAVE=$STATE/$C; [ "$STAGE" = recon ] && SAVE=${OUT:?set OUT for recon}/$C
  $PYTHON -u heldout/wide/eval_wide.py \
    --nsg_checkpoint n_sg/checkpoints_n_sg_k50/best_model.pt \
    --wyckoff_checkpoint wyckoff/checkpoints_wyckoff_ranker_k50_kcurr/best_model.pt \
    --transport_checkpoint transport/checkpoints_transport_k50/best_model.pt \
    --test_cache $CACHE \
    --top_n $TOP_N --top_sg $TOP_SG --device $DEV --lattice_threshold 0.05 --wyckoff_base $WBASE \
    --wyckoff_multiplier $WMULT --wyckoff_max $WMAX --wyckoff_temp 1.0 --top_k_reconstruct $TOPK \
    --n_show 0 --timeout_s 900 --composition_source recovered --stage $STAGE \
    --state_dir $STATE/$C/state --lattice_source recovered --wide_search \
    --exact_stop 1e-3 --extend_k 5 --no_refit --extend_exact_only --chem_scorer featuriser $EXTRA \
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
