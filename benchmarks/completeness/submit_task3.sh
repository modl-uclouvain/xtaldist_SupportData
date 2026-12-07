#!/bin/bash
#SBATCH --job-name=e5_task3
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs_e5/%x_%j.out
#SBATCH --error=logs_e5/%x_%j.err

set -euo pipefail

echo "=== E5 Task 3: Composition injectivity ==="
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

# Task 3a: Synthetic formula enumeration (instant)
echo "--- Task 3a: Synthetic formula enumeration ---"
python xtaldist-dev/benchmarks/completeness/task3_composition_injectivity/enumeration/generate_formulas.py \
    --n-max 20 \
    --per-type-list 10000,15000,20000,25000,30000 \
    --output-dir $XE/E5_completeness/task3_composition_injectivity/results
echo ""

# Task 3b: Real 100K composition extraction (~5 min)
echo "--- Task 3b: Real 100K composition extraction ---"
python xtaldist-dev/benchmarks/completeness/task3_composition_injectivity/real_sample/extract_compositions.py \
    --n-samples 100000 \
    --output-dir $XE/E5_completeness/task3_composition_injectivity/results
echo ""

# Task 3c: Compression sweep (~10 min)
echo "--- Task 3c: Compression sweep ---"
python xtaldist-dev/benchmarks/completeness/task3_composition_injectivity/compression_sweep/run_compression_sweep.py \
    --synthetic-path $XE/E5_completeness/task3_composition_injectivity/results/synthetic_formulas.npz \
    --real-path $XE/E5_completeness/task3_composition_injectivity/results/real_compositions.npz \
    --checkpoint-dir $XE/E5_completeness/task3_composition_injectivity/results \
    --resume
echo ""

# Task 3d: Coherence-optimized projection
echo "--- Task 3d: Coherence-optimized projection ---"
for emb in mattervial substitution; do
    for k in 5 10 15 20 25 30 35 40 45 50; do
        python xtaldist-dev/benchmarks/completeness/task3_composition_injectivity/supervised_map/train_supervised_map.py \
            --k $k \
            --embedding $emb \
            --epochs 500 \
            --synthetic-path $XE/E5_completeness/task3_composition_injectivity/results/synthetic_formulas.npz \
            --real-path $XE/E5_completeness/task3_composition_injectivity/results/real_compositions.npz \
            --checkpoint-dir $XE/E5_completeness/task3_composition_injectivity/results
    done
done
echo ""

# Plots
echo "--- Generating plots ---"
python xtaldist-dev/benchmarks/completeness/plot_results.py
echo ""

echo "End: $(date)"
