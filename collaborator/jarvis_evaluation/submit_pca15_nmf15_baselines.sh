#!/bin/bash
#SBATCH --job-name=jarvis_pca15
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/jarvis_evaluation/logs/jarvis_pca15_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/jarvis_evaluation/logs/jarvis_pca15_%A_%a.err

# JARVIS 10K PCA-15 / NMF-15 new baselines:
#   0: matrix_fingerprint with PCA-15 Hull + Global (needs geometry cache build)
#   1: composition_only baselines (PCA-15 Hull, NMF-15 Global, NMF-15 Hull)
#
# Usage:
#   sbatch submit_pca15_nmf15_baselines.sh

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

TASK_ID=${SLURM_ARRAY_TASK_ID:-0}

echo "=========================================="
echo "JARVIS PCA-15 / NMF-15 baselines — task $TASK_ID"
echo "Started: $(date)  Job ID: ${SLURM_JOB_ID:-local}"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-1}"
echo "=========================================="

case $TASK_ID in
    0)
        echo "Running matrix_fingerprint with PCA-15 compressed Hull + Global..."
        python run_e6_sweep_10k.py \
            --jarvis-structures "$JARVIS_STRUCTURES" \
            --jarvis-features "$JARVIS_FEATURES" \
            --static-embeddings-dir "$STATIC_EMBEDDINGS" \
            --subsample-dir "$SUBSAMPLE_DIR" \
            --output-dir "$SUBSAMPLE_DIR" \
            --fusion-modes matrix_fingerprint \
            --w-chem-values 0.0 0.1 0.25 0.5 0.75 1.0
        ;;
    1)
        echo "Running composition-only baselines (PCA-15 Hull, NMF-15 Global, NMF-15 Hull)..."
        python run_e6_sweep_10k.py \
            --jarvis-structures "$JARVIS_STRUCTURES" \
            --jarvis-features "$JARVIS_FEATURES" \
            --static-embeddings-dir "$STATIC_EMBEDDINGS" \
            --subsample-dir "$SUBSAMPLE_DIR" \
            --output-dir "$SUBSAMPLE_DIR" \
            --fusion-modes composition_only_hull_pca15 composition_only_global_nmf15 composition_only_hull_nmf15
        ;;
    *)
        echo "ERROR: Unknown TASK_ID=$TASK_ID"
        exit 1
        ;;
esac

echo "=========================================="
echo "Task $TASK_ID complete: $(date)"
echo "=========================================="
