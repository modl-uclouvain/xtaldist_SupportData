#!/bin/bash
#SBATCH --partition=debug
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=1:30:00
#SBATCH --job-name=t53_regen
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/elemental_embeddings_benchmarking/logs/t53_regen_%j.out

set -euo pipefail

BENCH="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/elemental_embeddings_benchmarking"
PIPE="/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/elemental_embeddings_pipeline"
DATA="/path/to/xtaldist_workspace/alexandria_full_db/alexandria_mv1_featurized"

mkdir -p "$BENCH/logs"

source /path/to/xtaldist_workspace/xtaldist_env/bin/activate

cd "$BENCH"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python phase5_dynamic_embeddings.py \
    --run-only 3 \
    --parquet-dir "$DATA/alexandria_parquet" \
    --atomic-dir  "$DATA/alexandria_atomic_features" \
    --output-dir  "$PIPE/elemental_embeddings" \
    --figures-dir "$BENCH/figures"
