#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --job-name=b18_feat
#SBATCH --output=logs/b18_%x_%A_%a.out
#SBATCH --error=logs/b18_%x_%A_%a.err
# P2. MODE=featurize: array task t -> (split, chunk) over train 0-27, val 0-3, test 0-3 (36 tasks);
# 20k structures each, F0 at ~0.6 s/structure/core (b13 pilot) -> ~7 min on 32 cores, ceiling 40 min.
# MODE=analyze: grouping + StructureMatcher on candidates (<= 300k) + audit; submit with --time=03:00:00.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd "$HERE"
if [ "${MODE:-featurize}" = featurize ]; then
  t=$SLURM_ARRAY_TASK_ID
  if [ $t -lt 28 ]; then S=train; C=$t; elif [ $t -lt 32 ]; then S=val; C=$((t-28)); else S=test; C=$((t-32)); fi
  OMP_NUM_THREADS=1 python -u b18_dedup.py featurize --split $S --chunk $C --n-jobs 32
else
  OMP_NUM_THREADS=1 python -u b18_dedup.py analyze --n-jobs 32 --form ${FORM:-F0}
fi
