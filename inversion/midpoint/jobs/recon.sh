#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --job-name=mid_rec
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%A_%a.err
# Recon stage. Needs MODE and CFGS (space-separated configs). Array task id -> cell (full) ; without an array all
# configs x cells run in parallel in this allocation (tests; CPT_PAR CPUs per process).
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
source midpoint/jobs/cfg.sh
for c in $CFGS; do
  if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then (setcfg $c; STAGE=recon CELLS="$CELLS_CPU" bash $RUN)
  else (setcfg $c; STAGE=recon CELLS="$CELLS_CPU" NPAR=3 CPT_PAR=${CPT_PAR:-2} bash $RUN) & fi
done
wait
echo "recon done"
