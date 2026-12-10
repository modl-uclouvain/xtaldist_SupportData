#!/bin/bash
#SBATCH --job-name=jarvis_wilcox_pca15
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/jarvis_evaluation/logs/jarvis_wilcoxon_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/jarvis_evaluation/logs/jarvis_wilcoxon_%j.err

# JARVIS 10K Wilcoxon post-processing
# Recomputes distance matrices + residuals for all baselines (including
# coulomb_eigen and coulomb_sorted) and runs paired Wilcoxon tests.
#
# Usage:
#   sbatch submit_wilcoxon.sh

set -euo pipefail

# Code and small results live in the repository. The JARVIS CSVs, GNN embeddings
# and logs stay in the xtaldist_experiments run directory ($XTALDIST_EXPERIMENTS);
# $XTALDIST_JARVIS_DATA overrides the folder holding the two JARVIS CSVs.
REPO_DIR="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev"
BASE_DIR="${XTALDIST_EXPERIMENTS:-$REPO_DIR/../xtaldist_experiments}"
SCRIPT_DIR="$REPO_DIR/collaborator/jarvis_evaluation"
JARVIS_DATA="${XTALDIST_JARVIS_DATA:-$BASE_DIR/jarvis_evaluation/data}"

JARVIS_STRUCTURES="$JARVIS_DATA/jarvis_dft_3d_with_structures.csv"
JARVIS_FEATURES="$JARVIS_DATA/jarvis_dft_3d_mattervial_features.csv"
STATIC_EMBEDDINGS="$REPO_DIR/benchmarks/elemental_embeddings_benchmarking/elemental_embeddings"
GNN_EMBEDDINGS="$BASE_DIR/jarvis_evaluation/gnn_embeddings/gnn_embeddings_10k.h5"

# Repository layout: results/ holds what results/subsample_10k/ held in xtaldist_experiments.
SUBSAMPLE_DIR="$SCRIPT_DIR/results"
LOGS_DIR="$BASE_DIR/jarvis_evaluation/logs"

mkdir -p "$LOGS_DIR"

# Activate conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ML39

export PYTHONPATH="$SCRIPT_DIR:$REPO_DIR/benchmarks/jarvis:$REPO_DIR/src:${PYTHONPATH:-}"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}

cd "$SCRIPT_DIR"

echo "=========================================="
echo "JARVIS Wilcoxon post-processing"
echo "Started: $(date)  Job ID: ${SLURM_JOB_ID:-local}"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-1}"
echo "=========================================="

python run_e6_wilcoxon.py \
    --jarvis-structures "$JARVIS_STRUCTURES" \
    --jarvis-features "$JARVIS_FEATURES" \
    --static-embeddings-dir "$STATIC_EMBEDDINGS" \
    --subsample-dir "$SUBSAMPLE_DIR" \
    --output-dir "$SCRIPT_DIR/results/wilcoxon_pca15_mf" \
    --gnn-embeddings-path "$GNN_EMBEDDINGS" \
    --n-jobs 32 \
    --k 10 \
    --aamd-configs xtaldist_global_pca15_matrix_fingerprint_w1.00 xtaldist_hull_pca15_matrix_fingerprint_w1.00

echo "=========================================="
echo "Wilcoxon complete: $(date)"
echo "=========================================="
