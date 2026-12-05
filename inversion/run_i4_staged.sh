#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --job-name=i4_staged
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%A_%a.err
# I-f baseline, staged (COMPUTE_PLAN I-f): stratified N=2..20 x SOURCE {label, recovered}.
# STAGE=nsg|rank (GPU, one job, loops over the 38 (N, SOURCE) cells);
# STAGE=lattice|recon (CPU array 0-37: task t -> N = 2 + t % 19, SOURCE = label if t < 19 else recovered).
# Partition/resources/time are given at submission (see the submit commands in COMPUTE_PLAN status log).
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
run_cell () { SLURM_ARRAY_TASK_ID=$1 SOURCE=$2 MODE=recon STAGE=$STAGE DEVICE=$DEVICE TIMEOUT=${TIMEOUT:-300} \
  bash submit_i4_pipeline.sh 2>&1 | grep -vE "it/s|s/it|Warning|warn" | tail -2; }
if [ "$STAGE" = nsg ] || [ "$STAGE" = rank ]; then
  DEVICE=cuda
  for SRC in label recovered; do for N in $(seq 2 20); do run_cell $N $SRC; done; done
else
  DEVICE=cpu
  t=$SLURM_ARRAY_TASK_ID; N=$((2 + t % 19)); SRC=label; [ $t -ge 19 ] && SRC=recovered
  run_cell $N $SRC
fi
