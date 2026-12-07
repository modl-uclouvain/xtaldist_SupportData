#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --job-name=mid_p2
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.err
# Phase 2 (CPU): lattice stage (with --lattice_fixes, time-limited) for m2p, m2o, m3a, m3b;
# then oracle_lattice (m2o, fallback only) and m3c_lattice (c <- b + projected morph cells). Needs MODE.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
source midpoint/jobs/cfg.sh
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
# lattice stage = state_tools.py lattice_safe (decoder fit with a 60 s limit per SG (120 s in the test); see its docstring)
for c in m2p m2o m3a m3b; do setcfg $c
  $PY midpoint/state_tools.py lattice_safe --cache $CACHE --idx ${IDX}$ALLC.npy --state $STATE --n-jobs $SLURM_CPUS_PER_TASK --fit-limit ${FIT_LIMIT:-60}
done
setcfg m2o; $PY midpoint/state_tools.py oracle_lattice --cache $CACHE --idx ${IDX}$ALLC.npy --state $STATE
setcfg m3c; $PY midpoint/state_tools.py m3c_lattice --cache $CACHE --idx ${IDX}$ALLC.npy --state $STATE --src $R3/st_b
echo "phase2 done"
