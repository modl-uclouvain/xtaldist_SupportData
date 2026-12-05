#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/logs/%x_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/logs/%x_%A_%a.err
# Phase S2a (GPU): starts + MACE relaxation (oracle_relax.py), one chunk of 8 rows per array task, 4 processes per GPU.
# SET=u252|g304; optional CHUNKS (loop instead of the array id), CONFIGS, ROWS (instead of the chunk), LIMIT (first rows
# of the chunk), TAG, PRE=1 (T1 pre-MACE check).
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/slurm/env.sh
gpu_env
: "${SET:?}"
if [ "${PRE:-0}" = 1 ]; then $PY -u tests/t1_port_check.py --pre; fi
for CH in ${CHUNKS:-${SLURM_ARRAY_TASK_ID:-0}}; do
  $PY -u oracle_relax.py --set $SET --chunk $CH --procs 4 ${CONFIGS:+--configs $CONFIGS} ${ROWS:+--rows $ROWS} \
      ${LIMIT:+--limit $LIMIT} ${TAG:+--tag $TAG}
done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv || true
