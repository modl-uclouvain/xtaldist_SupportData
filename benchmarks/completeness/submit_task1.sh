#!/bin/bash
#SBATCH --job-name=e5_task1
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs_e5/%x_%j.out
#SBATCH --error=logs_e5/%x_%j.err

set -euo pipefail

echo "=== E5 Task 1: Schiemann lattice recovery ==="
echo "Start: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "CPUs: $SLURM_CPUS_PER_TASK"

cd /path/to/xtaldist_workspace/xtaldist_development
# Code runs from the repository; run data stay in xtaldist_experiments ($XTALDIST_EXPERIMENTS).
XE="${XTALDIST_EXPERIMENTS:-$PWD/xtaldist_experiments}"
export PYTHONPATH="xtaldist-dev/src:xtaldist-dev/benchmarks:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p logs_e5

python xtaldist-dev/benchmarks/completeness/task1_schiemann_recovery/run_task1.py \
    --n-per-system 10000 \
    --k 50 \
    --n-random 40 \
    --n-jobs $SLURM_CPUS_PER_TASK \
    --checkpoint-dir $XE/E5_completeness/task1_schiemann_recovery/results

echo "End: $(date)"
