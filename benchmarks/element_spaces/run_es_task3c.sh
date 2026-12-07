#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=es_t3c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# J8: task 3c composition recovery for the GM spaces and equal-dimension PCA/NMF controls (36 grid
# points, 80 common candidate elements) -> benchmarks/completeness/results/task3c_gm_rows.csv
# (one row per grid point, existing rows skipped).
set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/element_spaces/es_common.sh
use_xtaldist
E5=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/E5_completeness/task3_composition_injectivity/results
echo "Start $(date) cpus=$NJ"
python -u "$REPO/benchmarks/completeness/task3_composition_injectivity/compression_sweep/run_gm_rows.py" \
    --synthetic-path "$E5/synthetic_formulas.npz" --real-path "$E5/real_compositions.npz" \
    --out "$REPO/benchmarks/completeness/results/task3c_gm_rows.csv" --n-jobs "$NJ"
echo "End $(date)"
