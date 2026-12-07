#!/bin/bash
#SBATCH --job-name=e5_task3_real100k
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

echo "=== E5 Task 3c: Compression sweep — 100K real rerun ==="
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

RESULTS_DIR="$XE/E5_completeness/task3_composition_injectivity/results"
CSV="$RESULTS_DIR/task3c_compression_sweep.csv"

# Backup the existing CSV (only on first run; skip if backup exists)
if [ ! -f "${CSV}.bak_10k" ]; then
    cp "$CSV" "${CSV}.bak_10k"
    # Remove existing real rows so --resume will rerun them with 100K
    python3 -c "
import pandas as pd
df = pd.read_csv('$CSV')
before = len(df)
df = df[df['formula_source'] != 'real']
after = len(df)
df.to_csv('$CSV', index=False)
print(f'Removed {before - after} real rows ({before} -> {after})')
"
fi

# Rerun with 100K real, parallelized NNLS
python xtaldist-dev/benchmarks/completeness/task3_composition_injectivity/compression_sweep/run_compression_sweep.py \
    --synthetic-path "$RESULTS_DIR/synthetic_formulas.npz" \
    --real-path "$RESULTS_DIR/real_compositions.npz" \
    --checkpoint-dir "$RESULTS_DIR" \
    --n-jobs 16 \
    --resume

echo ""
echo "End: $(date)"
