#!/bin/bash
# Helper to schedule the GPU training job to start after the cache build.
# Usage:
#   ./submit_train_gpu.sh <CACHE_JOBID>
# Or, to start strictly 10 hours from now without waiting for cache:
#   sbatch --begin=now+10hours train_gpu_slurm.sh

CACHE_JOBID=$1

if [ -z "$CACHE_JOBID" ]; then
    echo "Usage: ./submit_train_gpu.sh <CACHE_JOBID>"
    echo "To submit without cache dependency: sbatch --begin=now+10hours train_gpu_slurm.sh"
    exit 1
fi

sbatch --dependency=afterok:${CACHE_JOBID} train_gpu_slurm.sh
