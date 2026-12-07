#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --job-name=t3_build
#SBATCH --nodes=1
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/t3_generated/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/t3_generated/logs/%x_%j.err
# T3 cache build: validate -> pool -> encode -> select (t3_build.py). Env: DATA (output dir), LIMIT (structures
# per generated set, tests), NVAL (test rows re-encoded for validation). Usage:
#   test: sbatch -p debug -t 00:45:00 -c 32 --mem=100G --export=ALL,DATA=t3_generated/data_test,LIMIT=300 t3_generated/submit_t3_build.sh
#   full: sbatch -p shared -t <T> -c 32 --mem=120G t3_generated/submit_t3_build.sh
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh
conda activate orb_env
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE
NJ=${SLURM_CPUS_PER_TASK:-32}
A="--n-jobs $NJ ${DATA:+--data $DATA} ${LIMIT:+--limit $LIMIT}"
for S in validate pool encode select; do
  echo "== $S $(date)"
  [ $S = validate ] && { python -u t3_generated/t3_build.py validate --n-jobs $NJ --n-val ${NVAL:-20} 2>&1 | grep -vE "Warning|target_vol"; continue; }
  [ $S = pool ] && [ -s ${DATA:-t3_generated/data}/pool.pkl ] && { echo "pool exists"; continue; }
  python -u t3_generated/t3_build.py $S $A 2>&1 | grep -vE "Warning|target_vol"
done
echo "== done $(date)"
