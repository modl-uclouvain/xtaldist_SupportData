#!/bin/bash
#SBATCH --job-name=e5_task4
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs_e5/%x_%j.out
#SBATCH --error=logs_e5/%x_%j.err

set -euo pipefail

echo "=== E5 Task 4: Vacancy/disorder composition recovery ==="
echo "Start: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "CPUs: $SLURM_CPUS_PER_TASK"

cd /path/to/xtaldist_workspace/xtaldist_development
# Code runs from the repository; run data stay in xtaldist_experiments ($XTALDIST_EXPERIMENTS).
XE="${XTALDIST_EXPERIMENTS:-$PWD/xtaldist_experiments}"
export PYTHONPATH="xtaldist-dev/src:xtaldist-dev/benchmarks:${PYTHONPATH:-}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

mkdir -p logs_e5

# Task 4 depends on Task 3b output (real_compositions.npz)
# If Task 3 hasn't run yet, use --real-path to point to a pre-existing file
REAL_PATH="$XE/E5_completeness/task3_composition_injectivity/results/real_compositions.npz"

if [ ! -f "$REAL_PATH" ]; then
    echo "WARNING: $REAL_PATH not found. Task 4 requires Task 3b output."
    echo "Run submit_task3.sh first, or provide --real-path to an existing file."
    exit 1
fi

python xtaldist-dev/benchmarks/completeness/task4_vacancy_retrieval/run_task4.py \
    --n-queries 20000 \
    --n-ref 100000 \
    --max-vacant 3 \
    --vacancy-fractions 0.05,0.10,0.15,0.20,0.25,0.30,0.50 \
    --real-path "$REAL_PATH" \
    --checkpoint-dir $XE/E5_completeness/task4_vacancy_retrieval/results \
    --n-jobs 16 \
    --resume

echo ""
echo "--- Generating plots ---"
python xtaldist-dev/benchmarks/completeness/plot_results.py

echo "End: $(date)"
