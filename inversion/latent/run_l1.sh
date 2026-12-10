#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%A_%a.err
# L1 decoding robustness (COMPUTE_PLAN_20261121.md): noisy R_ext through the full staged pipeline, final decoder
# (S1b + S2 + retrieval, recovered cell, wide search, 900 s). Stages in order nsg -> lattice -> rank -> recon.
#   STAGE=nsg|rank  : GPU, one job looping over all (SIGMA, N) cells
#   STAGE=lattice|recon : CPU array, task t -> SIGMA = SIGMAS[t / 11], N = 2 + t % 11  (t = 0..43)
# Optional: SIGMAS="0.03" N_LIST="6" LIMIT=2 for tests. Resumable per row (state + records.jsonl).
# CACHE_DIR, IDX_DIR (optional, 2026-12-08): folders of the noisy caches and of the row lists
#   (defaults common/cache/l1 and eval_sets/l1; the lattice-recovery rerun uses latfix_20261207/l1).
# DECODER_FLAGS (optional, 2026-11-26): extra decoder flags, e.g. "--lattice_fixes --cell_check_either" (final decoder).
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} JAX_PLATFORMS=cpu
read -r -a SIG <<< "${SIGMAS:-0.0 0.01 0.03 0.1}"
read -r -a NL <<< "${N_LIST:-2 3 4 5 6 7 8 9 10 11 12}"
OUTROOT=${OUTROOT:-latent/results_l1}
# RETR=0: coordinate search alone (no retrieval initialiser)
if [ "${RETR:-1}" = 1 ]; then RETR_FLAG="--retrieval_index common/cache/retrieval_index_k50.pkl"; else RETR_FLAG=""; fi
cell () {  # $1 sigma, $2 N, $3 device
  local S=$1 N=$(printf %02d $2) DEV=$3
  local D=$OUTROOT/sigma$S/N$N
  $PYTHON -c "import numpy,sys; sys.exit(0 if len(numpy.load('${IDX_DIR:-eval_sets/l1}/test_l1_N$N.npy')) else 1)" \
    || { echo "no rows for sigma $S N $N"; return 0; }  # empty row list (lattice-recovery rerun)
  $PYTHON -u eval_pipeline_pruned.py \
    --nsg_checkpoint n_sg/checkpoints_n_sg_k50/best_model.pt \
    --wyckoff_checkpoint wyckoff/checkpoints_wyckoff_ranker_k50_kcurr/best_model.pt \
    --transport_checkpoint transport/checkpoints_transport_k50/best_model.pt \
    --test_cache ${CACHE_DIR:-common/cache/l1}/test_l1_sigma${S}_k50_cache.h5 \
    --top_n 5 --top_sg 5 --device $DEV --lattice_threshold 0.05 --wyckoff_base 30 \
    --wyckoff_multiplier 10 --wyckoff_max 300 --wyckoff_temp 1.0 --top_k_reconstruct 25 \
    --n_show 0 --timeout_s 900 --composition_source recovered --stage $STAGE \
    --state_dir $D/state --lattice_source recovered --wide_search \
    --exact_stop 1e-3 --extend_k 5 --no_refit --extend_exact_only --chem_scorer featuriser ${DECODER_FLAGS:-} \
    ${RETR_FLAG} \
    --indices ${IDX_DIR:-eval_sets/l1}/test_l1_N$N.npy ${LIMIT:+--limit $LIMIT} --save_dir $D
}
if [ "$STAGE" = nsg ] || [ "$STAGE" = rank ]; then
  export LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-}; export LD_PRELOAD=$OV/libcudnn.so.9
  $PYTHON -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no CUDA"; exit 1; }
  for S in "${SIG[@]}"; do for N in "${NL[@]}"; do
    echo "== $STAGE sigma=$S N=$N"; cell $S $N cuda 2>&1 | grep -vE "it/s|s/it|Warning|warn" | tail -2
  done; done
else
  t=$SLURM_ARRAY_TASK_ID; nN=${#NL[@]}
  cell ${SIG[$((t / nN))]} ${NL[$((t % nN))]} cpu
fi
