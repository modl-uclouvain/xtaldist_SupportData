#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%A_%a.err
# Midpoint pilot runner: copy of latent/run_staged.sh (final decoder: S1b + S2, recovered cell and composition,
# wide search, 900 s) with --lattice_fixes always on, and:
#   one flat state directory $STATE/state for all cells (the GPU stages run once on ${IDX}all.npy);
#   SEEDS  (--seed_file), LATSRC (--lattice_source, default recovered), TOPK (--top_k_reconstruct, default 25).
#   CACHE   R_ext cache (.h5)                 PARQUET  ground-truth parquet (structure per cache row)
#   IDX     row-list prefix; cells IDX<c>.npy  CELLS    space-separated cell names
#   STATE   state root                        OUT      recon output root (records.jsonl per cell)
#   RETR=1  retrieval initialiser (recon)     STAGE    nsg|rank (GPU, cell "all") | lattice|recon (CPU)
#   LIMIT   rows per cell (tests)
# CPU stages: with SLURM_ARRAY_TASK_ID the task runs CELLS[id]; without it all CELLS run in parallel in this
# allocation (NPAR processes, default SLURM_CPUS_PER_TASK / OMP threads per process CPT, default 1).
# Resumable per row (state pickles + records.jsonl).
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
CPT=${CPT:-${SLURM_CPUS_PER_TASK:-4}}
[ -z "${SLURM_ARRAY_TASK_ID:-}" ] && { [ "$STAGE" = lattice ] || [ "$STAGE" = recon ]; } && CPT=${CPT_PAR:-1}
export OMP_NUM_THREADS=$CPT MKL_NUM_THREADS=$CPT JAX_PLATFORMS=cpu
: "${CACHE:?}" "${IDX:?}" "${CELLS:?}" "${STATE:?}" "${STAGE:?}"
read -r -a CL <<< "$CELLS"
EXTRA=""; [ "${RETR:-0}" = 1 ] && EXTRA="--retrieval_index common/cache/retrieval_index_k50.pkl"
[ -n "${PARQUET:-}" ] && EXTRA="$EXTRA --parquet_path $PARQUET"
[ -n "${SEEDS:-}" ] && EXTRA="$EXTRA --seed_file $SEEDS"
cell () {  # $1 cell, $2 device
  local C=$1 DEV=$2
  local SAVE=$STATE/stage_logs/$C; [ "$STAGE" = recon ] && SAVE=${OUT:?set OUT for recon}/$C
  $PYTHON -u eval_pipeline_pruned.py \
    --nsg_checkpoint n_sg/checkpoints_n_sg_k50/best_model.pt \
    --wyckoff_checkpoint wyckoff/checkpoints_wyckoff_ranker_k50_kcurr/best_model.pt \
    --transport_checkpoint transport/checkpoints_transport_k50/best_model.pt \
    --test_cache $CACHE \
    --top_n 5 --top_sg 5 --device $DEV --lattice_threshold 0.05 --wyckoff_base 30 \
    --wyckoff_multiplier 10 --wyckoff_max 300 --wyckoff_temp 1.0 --top_k_reconstruct ${TOPK:-25} \
    --n_show 0 --timeout_s 900 --composition_source recovered --stage $STAGE \
    --state_dir $STATE/state --lattice_source ${LATSRC:-recovered} --wide_search --lattice_fixes \
    --exact_stop 1e-3 --extend_k 5 --no_refit --extend_exact_only --chem_scorer featuriser $EXTRA \
    --indices ${IDX}$C.npy ${LIMIT:+--limit $LIMIT} --save_dir $SAVE
}
export -f cell; export PYTHON STAGE STATE OUT CACHE EXTRA IDX LIMIT TOPK LATSRC
if [ "$STAGE" = nsg ] || [ "$STAGE" = rank ]; then
  export LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-}; export LD_PRELOAD=$OV/libcudnn.so.9
  $PYTHON -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no CUDA"; exit 1; }
  for C in "${CL[@]}"; do
    [ -s ${IDX}$C.npy ] || continue
    echo "== $STAGE $C"; cell $C cuda 2>&1 | grep -vE "it/s|s/it|Warning|warn" | tail -2
  done
elif [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  cell ${CL[$SLURM_ARRAY_TASK_ID]} cpu
else
  NPAR=${NPAR:-$(( ${SLURM_CPUS_PER_TASK:-4} / CPT ))}
  LOGD=$STATE/stage_logs; [ "$STAGE" = recon ] && LOGD=$OUT/logs
  mkdir -p $LOGD
  printf '%s\n' "${CL[@]}" | xargs -P $NPAR -I{} bash -c 'cell {} cpu > '"$LOGD"'/{}_$STAGE.log 2>&1 || echo "cell {} failed"'
fi
