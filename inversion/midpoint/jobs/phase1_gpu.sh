#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --job-name=mid_p1
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.err
# Phase 1 (GPU): nsg stage for m2p, m3a, m3b; then oracle_nsg (m2o <- m2p) and m3c_nsg (c <- b). Needs MODE.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
source midpoint/jobs/cfg.sh
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src JAX_PLATFORMS=cpu
for c in m2p m3a m3b; do setcfg $c; STAGE=nsg CELLS=$ALLC bash $RUN; done
setcfg m2o; $PY midpoint/state_tools.py oracle_nsg --cache $CACHE --idx ${IDX}$ALLC.npy --state $STATE --src $R2/st_plain
setcfg m3c; $PY midpoint/state_tools.py m3c_nsg --cache $CACHE --idx ${IDX}$ALLC.npy --state $STATE --src $R3/st_b
echo "phase1 done"
