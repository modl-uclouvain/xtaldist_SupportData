#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=large
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=500G
#SBATCH --job-name=mid_recon
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.err
# Full recon stage of the six decoding configurations (CFGS, default all) x 25 cells (6 rows each), run as one
# pool of NP processes with CPT CPUs each (xargs), plus the projection (strategy e) first. large partition: the
# shared queue was estimated to start >1 day later (2026-11-26); 500G is the partition minimum.
# Resumable per row (records.jsonl per cell; proj.jsonl).
set -uo pipefail
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
export MODE=full PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src JAX_PLATFORMS=cpu
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
source midpoint/jobs/cfg.sh
T0=$(date +%s); el () { echo "[$(( $(date +%s) - T0 )) s] $*"; }
CPT=${CPT:-2}; NP=$(( SLURM_CPUS_PER_TASK / CPT ))
if [ "${PROJ:-1}" = 1 ]; then
  (cd midpoint; OMP_NUM_THREADS=1 python -u m3_project.py --rows all --out m3/proj --n-jobs $SLURM_CPUS_PER_TASK > logs/proj_${SLURM_JOB_ID}.log 2>&1); el projection
fi
jobs_list () { for c in ${CFGS:-m3c m3d m3b m3a m2o m2p}; do for k in $CELLS_CPU; do echo "$c $k"; done; done; }
runone () {
  set -u; source midpoint/jobs/cfg.sh; setcfg $1
  mkdir -p $OUT/logs
  STAGE=recon CELLS=$2 SLURM_ARRAY_TASK_ID=0 SLURM_CPUS_PER_TASK=$CPT bash $RUN > $OUT/logs/$2_recon.log 2>&1 || echo "$1 $2 failed"
}
export -f runone; export CPT MODE
jobs_list | xargs -P $NP -L 1 bash -c 'runone $0 $1'
el recon
