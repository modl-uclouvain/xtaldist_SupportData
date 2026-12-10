#!/bin/bash
#SBATCH --job-name=jarvis_mf_pca15
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/jarvis_evaluation/logs/jarvis_mf_pca15_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/jarvis_evaluation/logs/jarvis_mf_pca15_%j.err

# Matrix_fingerprint with PCA-15 compressed Hull + Global.
# Only w_chem=1.0 (Wilcoxon tests showed lambda=1 is best for MF).
# n_boot=100 for speed (10x faster than default 1000).
#
# Usage:
#   sbatch submit_mf_pca15_fast.sh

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
echo "MF PCA-15 (w_chem=1.0 only, n_boot=100)"
echo "Started: $(date)  Job ID: ${SLURM_JOB_ID:-local}"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-1}"
echo "=========================================="

python run_e6_sweep_10k.py \
    --jarvis-structures "$JARVIS_STRUCTURES" \
    --jarvis-features "$JARVIS_FEATURES" \
    --static-embeddings-dir "$STATIC_EMBEDDINGS" \
    --subsample-dir "$SUBSAMPLE_DIR" \
    --output-dir "$SUBSAMPLE_DIR" \
    --n-boot 100 \
    --fusion-modes matrix_fingerprint \
    --w-chem-values 1.0

echo "=========================================="
echo "Complete: $(date)"
echo "=========================================="
