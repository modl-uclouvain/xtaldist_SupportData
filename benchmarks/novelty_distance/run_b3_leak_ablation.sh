#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=b3_leak
#SBATCH --output=logs/b3_leak_%x_%A_%a.out
#SBATCH --error=logs/b3_leak_%x_%A_%a.err
# T10 train-leak block ablation. STAGE=calibrate | level (array 0-10) | summarize.
# Submit:
#   C=$(sbatch --parsable --export=STAGE=calibrate --cpus-per-task=4 --mem=48G --time=01:30:00 run_b3_leak_ablation.sh)
#   L=$(sbatch --parsable --dependency=afterok:$C --array=0-10 --export=STAGE=level --cpus-per-task=8 --mem=48G --time=01:00:00 run_b3_leak_ablation.sh)
#   sbatch --dependency=afterok:$L --export=STAGE=summarize --cpus-per-task=1 --mem=8G --time=00:10:00 run_b3_leak_ablation.sh
# Each stage writes its own JSON and skips work already done; resubmit on timeout.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$HERE"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -u b3_leak_ablation.py --stage $STAGE ${SLURM_ARRAY_TASK_ID:+--level-index $SLURM_ARRAY_TASK_ID} --n-jobs $SLURM_CPUS_PER_TASK
