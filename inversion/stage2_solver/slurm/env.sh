# Common environment of the stage-2 solver jobs (sourced). Runs from the run copy xtaldist_inv, orb_env python,
# single-threaded numpy / torch / JAX on CPU, imports verified at job start (no silent fallback).
set -euo pipefail
INV=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
cd $INV
PY=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
S2=$INV/stage2_solver
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu HDF5_USE_FILE_LOCKING=FALSE
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
gpu_env () {  # cuDNN overlay as final_cc/run_staged_cc.sh; the job fails without CUDA
  local OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
  export LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-}; export LD_PRELOAD=$OV/libcudnn.so.9
  $PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no CUDA"; exit 1; }
}
cd $S2
$PY -c "import adapters, solver, gm_port, match, mace_calc, gm_xtaldist.jax, pyxtal, jax, ase, mace, torch; \
from mace_calc import MODELS; assert all(p.exists() for p in MODELS.values()), 'MACE checkpoints missing'" \
  || { echo "import check failed"; exit 1; }
echo "host $(hostname) job ${SLURM_JOB_ID:-none} task ${SLURM_ARRAY_TASK_ID:-none} $(date)"
