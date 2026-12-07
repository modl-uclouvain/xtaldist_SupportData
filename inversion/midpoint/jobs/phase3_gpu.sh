#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --job-name=mid_p3
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.err
# Phase 3 (GPU): rank stage for m2p, m2o, m3a, m3b, m3c; oracle_wyckoff (m2o); seeds for d (CPU pool). Needs MODE.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
source midpoint/jobs/cfg.sh
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src JAX_PLATFORMS=cpu
for c in m2p m2o m3a m3b m3c; do setcfg $c; STAGE=rank CELLS=$ALLC bash $RUN; done
OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
setcfg m2o; LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-} LD_PRELOAD=$OV/libcudnn.so.9 \
  $PY midpoint/state_tools.py oracle_wyckoff --cache $CACHE --idx ${IDX}$ALLC.npy --state $STATE --device cuda
cd midpoint; OMP_NUM_THREADS=1 $PY -u m3_build.py seeds --state ../$R3/st_c --out ../$SEEDS_D --n-jobs 8
echo "phase3 done"
