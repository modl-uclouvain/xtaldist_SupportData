#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/latfix_20261207/logs/%x_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/latfix_20261207/logs/%x_%A_%a.err
# Rerun of the final decoder on the evaluation rows whose cached cell changes with the 2026-12-07 recover_lattice
# (plus unchanged control rows), with every flag of final_cc/run_staged_cc.sh (search, retrieval) and of
# stage2_solver/slurm/run_s2_recon.sh (solver). Differences from those runs, and nothing else:
#   cache   latfix_20261207/cache_eval_latfix.h5 (copy of the evaluation cache, lattice_params replaced on the rerun rows)
#   state   latfix_20261207/state/<cell>, outputs latfix_20261207/results_eval_{search,retr,s2}/<cell>
#   library xtaldist-dev/src (the former XTALDIST/src no longer exists)
# STAGE  nsg | rank (GPU, loop over cells) | lattice | search | retr (CPU array) | s2 (GPU array, solver)
# CELLS  space-separated cell names, rows in latfix_20261207/rows/<cell>.npy; array task id -> cell.  LIMIT rows/cell.
# Resumable per row (state + records.jsonl).
set -euo pipefail
INV=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
# SET    eval (default) | heldout | t3: folder latfix_20261207[/<set>], cache, outputs results_<set>_*; t3 passes its parquet
S=${SET:-eval}
L=$INV/latfix_20261207; CACHEF=$L/cache_eval_latfix.h5; PQ=""
if [ "$S" != eval ]; then L=$L/$S; CACHEF=$L/cache_latfix.h5; fi
[ "$S" = t3 ] && PQ="--parquet_path t3_generated/data/t3_gt.parquet"
cd $INV
PY=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
export HDF5_USE_FILE_LOCKING=FALSE JAX_PLATFORMS=cpu
OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
: "${STAGE:?}" "${CELLS:?}"
read -r -a CL <<< "$CELLS"
$PY -c "import xtaldist.lattice as L, inspect; assert 'volume' in inspect.signature(L.recover_lattice).parameters; print(L.__file__)"
gpu () {
  export LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-}; export LD_PRELOAD=$OV/libcudnn.so.9
  $PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no CUDA"; exit 1; }
}
cell () {  # $1 cell, $2 stage for eval_pipeline_pruned, $3 device, $4 save dir, rest: extra flags
  local C=$1 ST=$2 DEV=$3 SAVE=$4; shift 4
  $PY -u eval_pipeline_pruned.py \
    --nsg_checkpoint n_sg/checkpoints_n_sg_k50/best_model.pt \
    --wyckoff_checkpoint wyckoff/checkpoints_wyckoff_ranker_k50_kcurr/best_model.pt \
    --transport_checkpoint transport/checkpoints_transport_k50/best_model.pt \
    --test_cache $CACHEF $PQ \
    --top_n 5 --top_sg 5 --device $DEV --lattice_threshold 0.05 --wyckoff_base 30 \
    --wyckoff_multiplier 10 --wyckoff_max 300 --wyckoff_temp 1.0 --top_k_reconstruct 25 \
    --n_show 0 --timeout_s 900 --composition_source recovered --stage $ST \
    --state_dir $L/state/$C/state --lattice_source recovered --wide_search \
    --exact_stop 1e-3 --extend_k 5 --no_refit --extend_exact_only --chem_scorer featuriser --lattice_fixes \
    --cell_check_either "$@" --indices $L/rows/$C.npy ${LIMIT:+--limit $LIMIT} --save_dir $SAVE
}
case $STAGE in
  nsg|rank)
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}; gpu
    for C in "${CL[@]}"; do echo "== $STAGE $C"; cell $C $STAGE cuda $L/state/$C 2>&1 | grep -vE "it/s|s/it|Warning|warn" | tail -2; done ;;
  lattice)
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
    C=${CL[$SLURM_ARRAY_TASK_ID]}; cell $C lattice cpu $L/state/$C ;;
  search)
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
    C=${CL[$SLURM_ARRAY_TASK_ID]}; cell $C recon cpu $L/results_${S}_search/$C ;;
  retr)
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
    C=${CL[$SLURM_ARRAY_TASK_ID]}
    cell $C recon cpu $L/results_${S}_retr/$C --retrieval_index common/cache/retrieval_index_k50.pkl ;;
  s2)  # as stage2_solver/slurm/run_s2_recon.sh: single-threaded numpy/JAX, MACE on the GPU, 7 polish workers
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"; gpu
    (cd stage2_solver && $PY -c "import adapters, solver, gm_port, match, mace_calc, gm_xtaldist.jax, pyxtal, jax, ase, mace, torch; \
from mace_calc import MODELS; assert all(p.exists() for p in MODELS.values()), 'MACE checkpoints missing'") \
      || { echo "import check failed"; exit 1; }
    C=${CL[$SLURM_ARRAY_TASK_ID]}
    cell $C recon cpu $L/results_${S}_s2/$C --stage2_solver gm --s2_starts 32 --s2_mace_model small --s2_device cuda \
      --s2_workers 7 ;;
  *) echo "STAGE nsg|rank|lattice|search|retr|s2"; exit 1 ;;
esac
echo "done $STAGE $(date)"
