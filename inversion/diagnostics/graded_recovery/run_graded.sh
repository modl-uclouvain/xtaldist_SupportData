#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Graded recovery (graded_recovery.py). STAGE=index|sweep|relax|final; array task id = chunk; NCHUNKS; ARGS extra
# (e.g. "--limit 3" for tests). Partitions/resources given at submission (relax needs a GPU).
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/inversion/diagnostics/graded_recovery
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
python -u graded_recovery.py $STAGE --chunk ${SLURM_ARRAY_TASK_ID:-0} --nchunks ${NCHUNKS:-1} \
  --n-jobs ${SLURM_CPUS_PER_TASK:-4} ${ARGS:-}
